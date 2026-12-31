"""Skew-Matched Correlated Lock-In DP, Matchup-Aware Cutoffs, and Bipartite Lineup Optimizer."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
import itertools
from math import erf, exp, log, pi, sqrt
from typing import Any, Iterable, Mapping
import zlib

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState, build_player_bio_map_from_db
from sleeper_lockin.features import V6_FEATURES, build_live_player_features
from sleeper_lockin.model import LockInHybridModel
from sleeper_lockin.utils import calc_fpts_vec

CANONICAL_SLOT_SIMS = 1500

_SOFT_TISSUE_BODY_PARTS = (
    "hamstring", "groin", "calf", "quad", "achilles", "knee", "acl", "mcl",
    "meniscus", "ankle", "foot", "hip", "back", "lower back", "concussion",
    "head", "neck", "shoulder", "oblique",
)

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
    early_exit_prob: float = 0.0,
) -> np.ndarray:
    """Sample positive skewed outcomes preserving q16/q84 asymmetry, game correlation, and early-exit tail."""
    mu_safe = max(1.0, float(mu))
    d_sd = max(1.5, float(down_sd))
    u_sd = max(1.5, float(up_sd))
    eps = rng.standard_normal(n_sims)
    if game_shock is not None and len(game_shock) == n_sims:
        z = np.sqrt(rho) * game_shock + np.sqrt(1.0 - rho) * eps
    else:
        z = eps

    raw = np.maximum(0.0, np.where(z >= 0.0, mu_safe + u_sd * z, mu_safe + d_sd * z))
    ee_p = max(0.0, min(0.10, float(early_exit_prob)))
    if ee_p > 0.0:
        ee_mask = rng.random(n_sims) < ee_p
        if np.any(ee_mask):
            raw[ee_mask] = raw[ee_mask] * rng.uniform(0.15, 0.45, size=int(np.sum(ee_mask)))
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


def _sample_play_sequence(
    p_plays: list[float],
    n_sims: int,
    rng: np.random.Generator,
    is_b2b_flags: list[float] | None = None,
    injury_status: str | None = None,
) -> list[np.ndarray]:
    """Sample correlated multi-game play indicators with Markov injury carryover."""
    out: list[np.ndarray] = []
    prev_played: np.ndarray | None = None
    is_healthy_tier = injury_status not in {
        "Doubtful", "DTD", "Questionable", "GTD", "Out", "IR", "OFS", "SUS"
    }
    for i, p_raw in enumerate(p_plays):
        p_fresh = float(np.clip(p_raw, 0.0, 1.0))
        if p_fresh <= 0.0:
            plays = np.zeros(n_sims, dtype=bool)
        elif p_fresh >= 1.0:
            plays = np.ones(n_sims, dtype=bool)
        elif prev_played is None:
            plays = rng.random(n_sims) < p_fresh
        else:
            is_b2b = bool(is_b2b_flags and i < len(is_b2b_flags) and float(is_b2b_flags[i]) >= 0.5)
            p_carry = min(p_fresh, 0.72 if (is_healthy_tier and is_b2b) else 0.38)
            probs_i = np.where(prev_played, p_fresh, p_carry)
            plays = rng.random(n_sims) < probs_i
        out.append(plays)
        prev_played = plays
    return out


def solve_ev_dp(
    game_preds: list[tuple[float, ...]],
    p_plays: list[float] | None = None,
    bench_mu: float | None = None,
    sat_finish: bool = False,
    n_sims: int = 40_000,
    rng: np.random.Generator | None = None,
    game_shocks: list[np.ndarray | None] | None = None,
    is_b2b_flags: list[float] | None = None,
    early_exit_prob: float = 0.0,
    injury_status: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve EV-optimal Lock-In backward induction DP over remaining games."""
    n_g = len(game_preds)
    if n_g == 0:
        return np.zeros(n_sims, dtype=float), np.array([0.0], dtype=float)

    gen = rng or np.random.default_rng(2026)
    probs = p_plays if p_plays is not None else [0.96] * n_g
    play_seq = _sample_play_sequence(
        probs, n_sims, gen, is_b2b_flags=is_b2b_flags, injury_status=injury_status
    )
    draws: list[np.ndarray] = []
    for i, gp in enumerate(game_preds):
        mu = float(gp[0])
        if len(gp) >= 3:
            down_sd, up_sd = float(gp[1]), float(gp[2])
        else:
            down_sd = up_sd = float(gp[1])
        shock = game_shocks[i] if game_shocks and i < len(game_shocks) else None
        sim = simulate_skewed_draws(
            mu, down_sd, up_sd, n_sims, gen, game_shock=shock, early_exit_prob=early_exit_prob
        )
        draws.append(np.where(play_seq[i], sim, 0.0))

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


_INV_SQRT2 = 1.0 / sqrt(2.0)
_INV_SQRT2PI = 1.0 / sqrt(2.0 * pi)


def _norm_e_max(mu: float, sd: float, floor: float) -> float:
    """Closed-form E[max(N(mu, sd^2), floor)]."""
    if sd < 0.25:
        return mu if mu >= floor else floor
    z = (mu - floor) / sd
    if z >= 6.0:
        return mu
    if z <= -6.0:
        return floor
    phi = 0.5 * (1.0 + erf(z * _INV_SQRT2))
    pdf = exp(-0.5 * z * z) * _INV_SQRT2PI
    return mu * phi + floor * (1.0 - phi) + sd * pdf


def _can_play_slot(positions: tuple[str, ...], slot: str) -> bool:
    if slot == "UTIL":
        return True
    allowed = SLOT_ELIGIBILITY.get(slot, SLOT_ELIGIBILITY["UTIL"])
    return bool({str(p).upper() for p in positions} & allowed)


def _parse_tipoff_ts(g: dict) -> float:
    raw = str(g.get("tipoff_utc") or "").strip()
    if raw:
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    d = str(g.get("date") or "2099-01-01")
    try:
        return datetime.fromisoformat(d).timestamp()
    except ValueError:
        return 0.0


def _build_game_shock_map(
    week_schedule_df: pd.DataFrame,
    n_sims: int,
    seed: int = 2026,
    slot_sims: int = CANONICAL_SLOT_SIMS,
) -> dict[str, np.ndarray]:
    """Generate deterministic per-game shocks independent of total game list order or n_sims."""
    shock_len = max(int(n_sims), int(slot_sims), CANONICAL_SLOT_SIMS)
    shocks: dict[str, np.ndarray] = {}
    if len(week_schedule_df) > 0:
        for gid in week_schedule_df["game_id"].astype(str).unique():
            gid_seed = (int(seed) + 4242 + zlib.crc32(gid.encode("utf-8"))) & 0xFFFFFFFF
            shocks[gid] = np.random.default_rng(gid_seed).standard_normal(shock_len)
    return shocks


def _canonical_eval_draws(res: Mapping[str, Any]) -> np.ndarray:
    """Return canonical scenario draws used for cross-view Win% & margin calculations."""
    slot_draws = res.get("slot_eval_draws")
    if slot_draws is not None:
        return np.asarray(slot_draws, dtype=float)
    return np.asarray(res["total_draws"], dtype=float)


def _align_eval_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Align two scenario draw arrays by leading slice (shared game-shock index prefix)."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    m = min(len(arr_a), len(arr_b))
    if m == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    return arr_a[:m], arr_b[:m]


def _expand_slot_draws(eval_draws: np.ndarray, n_sims: int) -> np.ndarray:
    """Repeat canonical slot-sharing draws cleanly up to `n_sims` while preserving leading prefix."""
    arr = np.asarray(eval_draws, dtype=float)
    n_req = max(1, int(n_sims))
    if len(arr) == 0 or len(arr) == n_req:
        return arr
    return arr[np.arange(n_req, dtype=int) % len(arr)]


def _compute_matchup_odds(my_draws: np.ndarray, opp_draws: np.ndarray) -> dict[str, float]:
    """Single canonical calculation for H2H Win%, uncertainty range, margin mean, and SD."""
    da, db = _align_eval_pair(my_draws, opp_draws)
    if len(da) == 0:
        return {
            "win_prob": 0.5,
            "win_prob_low": 0.5,
            "win_prob_high": 0.5,
            "margin_mean": 0.0,
            "margin_sd": 0.0,
        }
    diff = da - db
    margin_sd = float(np.std(diff))
    shift = 0.35 * margin_sd
    wp = float(np.mean(diff > 0.0))
    wp_lo = float(np.mean((diff - shift) > 0.0))
    wp_hi = float(np.mean((diff + shift) > 0.0))
    return {
        "win_prob": round(wp, 4),
        "win_prob_low": round(wp_lo, 4),
        "win_prob_high": round(wp_hi, 4),
        "margin_mean": float(np.mean(diff)),
        "margin_sd": margin_sd,
    }


def _resolve_base_lock_state(
    plans: Mapping[str, "PlayerWeekPlan"],
    active_slots: list[str],
    effective_pinned_slots: Mapping[str, str],
    must_start_pids: Iterable[str],
    reserve_set: set[str],
    exclude_pid: str | None = None,
) -> tuple[list[str], float, set[str], dict[str, str], set[str]]:
    """Resolve open slots, locked points sum, and pinned PIDs consistently across all analyzers."""
    open_slots = list(active_slots)
    locked_sum = 0.0
    locked_pids: set[str] = set()
    resolved_pinned: dict[str, str] = {}

    for pid, sl in effective_pinned_slots.items():
        if pid == exclude_pid or pid not in plans or pid in reserve_set:
            continue
        if sl in open_slots:
            open_slots.remove(sl)
        resolved_pinned[pid] = sl
        locked_sum += float(plans[pid].sleeper_score)
        locked_pids.add(pid)

    unpinned_locked = [
        pid
        for pid in must_start_pids
        if pid != exclude_pid
        and pid not in locked_pids
        and pid in plans
        and pid not in reserve_set
        and plans[pid].status in {"LOCKED_USER", "LOCKED_EARLIER", "FINAL"}
    ]
    if unpinned_locked and open_slots:
        chosen_u, rem_u = _assign_tightest_collision_free_slots(unpinned_locked, open_slots, plans)
        if chosen_u is not None and rem_u is not None:
            open_slots = rem_u
            for sl, pid in chosen_u:
                resolved_pinned[pid] = sl
                locked_sum += float(plans[pid].sleeper_score)
                locked_pids.add(pid)
        else:
            for pid in unpinned_locked:
                if open_slots:
                    sl = open_slots.pop()
                    resolved_pinned[pid] = sl
                locked_sum += float(plans[pid].sleeper_score)
                locked_pids.add(pid)

    other_must_start = {
        pid
        for pid in must_start_pids
        if pid != exclude_pid
        and pid not in resolved_pinned
        and pid in plans
        and pid not in reserve_set
    }
    return open_slots, locked_sum, locked_pids, resolved_pinned, other_must_start


def build_slot_sharing_context(
    plans: Mapping[str, "PlayerWeekPlan"],
    game_shock_map: Mapping[str, np.ndarray] | None,
    n_sims: int,
    seed: int = 2026,
    rho: float = 0.20,
    slot_sims: int = CANONICAL_SLOT_SIMS,
) -> dict | None:
    """Pre-simulate correlated per-game draws & causal observation noise for slot-sharing rollout."""
    days_set: set[str] = set()
    has_dated_games = False
    for pl in plans.values():
        if pl.slot == "IR":
            continue
        if pl.status in {"OUT", "LOCKED_USER", "LOCKED_EARLIER", "FINAL", "WEEK_DONE"}:
            continue
        for g in pl.remaining_games:
            if "date" in g and "game_id" in g and "mu" in g:
                has_dated_games = True
                days_set.add(str(g["date"]))
    if not has_dated_games or not days_set:
        return None

    days_order = sorted(days_set)
    games_by_day: dict[str, list[tuple[float, str, dict]]] = {d: [] for d in days_order}
    player_positions: dict[str, tuple[str, ...]] = {}
    week_done_scores: dict[str, float] = {}
    for pid, pl in plans.items():
        if pl.slot == "IR":
            continue
        player_positions[pid] = pl.positions
        if pl.status == "WEEK_DONE" and pl.can_lock_prior and float(pl.sleeper_score or 0.0) > 0.0:
            week_done_scores[pid] = float(pl.sleeper_score)
            continue
        if pl.status in {"OUT", "LOCKED_USER", "LOCKED_EARLIER", "FINAL", "WEEK_DONE"}:
            continue
        for g in pl.remaining_games:
            d = str(g.get("date") or "")
            if d in games_by_day:
                games_by_day[d].append((_parse_tipoff_ts(g), pid, g))

    for d in days_order:
        games_by_day[d].sort(key=lambda x: (x[0], x[1]))

    m_eval = min(max(1, min(20_000, int(slot_sims))), int(n_sims))
    rng = np.random.default_rng(seed + 7711)
    sim_scores: dict[tuple[str, str], np.ndarray] = {}
    sim_z: dict[tuple[str, str], np.ndarray] = {}
    sim_plays: dict[tuple[str, str], np.ndarray] = {}
    obs_eta: dict[tuple[str, str], np.ndarray] = {}
    game_meta: dict[tuple[str, str], dict] = {}
    local_shocks: dict[str, np.ndarray] = {}

    # Pre-sample Markov-correlated play indicators chronologically per player
    sim_plays: dict[tuple[str, str], np.ndarray] = {}
    game_p_play: dict[tuple[str, str], float] = {}
    games_by_player: dict[str, list[tuple[Any, dict]]] = defaultdict(list)
    seen_pg: set[tuple[str, str]] = set()
    for d in days_order:
        for ts, pid, g in games_by_day[d]:
            gid = str(g["game_id"])
            key = (pid, gid)
            if key in seen_pg:
                continue
            seen_pg.add(key)
            games_by_player[pid].append((ts, g))
    for pid, g_list in games_by_player.items():
        plan = plans[pid]
        p_seq_probs: list[float] = []
        b2b_flags: list[float] = []
        gids: list[str] = []
        for _, g in g_list:
            gid = str(g["game_id"])
            p_val = float(
                g.get(
                    "p_play",
                    compute_game_play_prob(
                        plan.injury_status,
                        age=plan.player_age,
                        is_b2b=float(g.get("is_b2b", 0.0)),
                        games_last_7d=float(g.get("games_last_7d", 3.0)),
                        avail_rate=plan.avail_rate,
                        height_in=g.get("player_height_in"),
                        bmi=g.get("player_bmi"),
                        injury_body_part=g.get("injury_body_part"),
                    ),
                )
            )
            p_seq_probs.append(p_val)
            b2b_flags.append(float(g.get("is_b2b", 0.0)))
            gids.append(gid)
            game_p_play[(pid, gid)] = p_val
        plays_arrs = _sample_play_sequence(
            p_seq_probs, m_eval, rng, is_b2b_flags=b2b_flags, injury_status=plan.injury_status
        )
        for gid, pl_arr in zip(gids, plays_arrs):
            sim_plays[(pid, gid)] = pl_arr

    for d in days_order:
        for ts, pid, g in games_by_day[d]:
            gid = str(g["game_id"])
            key = (pid, gid)
            if key in sim_scores:
                continue
            shock = None
            if game_shock_map is not None and gid in game_shock_map:
                shock = game_shock_map[gid]
            else:
                if gid not in local_shocks:
                    local_shocks[gid] = rng.standard_normal(m_eval)
                shock = local_shocks[gid]

            plan = plans[pid]
            p_play = game_p_play.get(key, _p_play_from_injury(plan.injury_status))
            mu_safe = max(1.0, float(g["mu"]))
            d_sd = max(1.5, float(g.get("down_sd", g.get("sd", 6.5))))
            u_sd = max(1.5, float(g.get("up_sd", g.get("sd", 6.5))))
            eps = rng.standard_normal(m_eval)
            z = np.sqrt(rho) * shock[:m_eval] + np.sqrt(1.0 - rho) * eps
            raw = np.maximum(0.0, np.where(z >= 0.0, mu_safe + u_sd * z, mu_safe + d_sd * z))
            ee_p = max(0.0, min(0.10, float(getattr(plan, "early_exit_rate", 0.0) or 0.0)))
            if ee_p > 0.0:
                ee_mask = rng.random(m_eval) < ee_p
                if np.any(ee_mask):
                    raw[ee_mask] = raw[ee_mask] * rng.uniform(0.15, 0.45, size=int(np.sum(ee_mask)))
            raw_mean = float(np.mean(raw))
            if raw_mean > 0.5:
                raw = raw * (mu_safe / raw_mean)
            plays = sim_plays[key]
            sim_scores[key] = np.where(plays, raw, 0.0)
            sim_z[key] = z
            obs_eta[key] = rng.standard_normal(m_eval)
            game_meta[key] = {
                "ts": ts,
                "mu": mu_safe,
                "sd": 0.5 * (d_sd + u_sd),
                "p_play": p_play,
            }

    # Precompute per-player remaining EV from each day index onward
    rem_ev_cache: dict[tuple[str, int], float] = {}
    for pid in plans:
        for d_idx in range(len(days_order) + 1):
            evs = [
                float(g["mu"]) * game_p_play.get((pid, str(g["game_id"])), _p_play_from_injury(plans[pid].injury_status))
                for j in range(d_idx, len(days_order))
                for _, p, g in games_by_day[days_order[j]]
                if p == pid
            ]
            if not evs:
                rem_ev_cache[(pid, d_idx)] = 0.0
            else:
                v = evs[-1]
                for mu in reversed(evs[:-1]):
                    v = _norm_e_max(mu, 7.2, v)
                rem_ev_cache[(pid, d_idx)] = v

    return {
        "n_sims": m_eval,
        "days_order": days_order,
        "games_by_day": games_by_day,
        "player_positions": player_positions,
        "sim_scores": sim_scores,
        "sim_z": sim_z,
        "sim_plays": sim_plays,
        "obs_eta": obs_eta,
        "game_meta": game_meta,
        "rem_ev_cache": rem_ev_cache,
        "week_done_scores": week_done_scores,
    }


def _matroid_select_pidxs(
    open_mask: int,
    n_open: int,
    p_slot_mask: list[int],
    pool: list[tuple[float, int]],
) -> list[int]:
    """Exact max-weight (transversal matroid) bipartite matching returning selected player indices."""
    n_pool = len(pool)
    if n_pool == 0 or open_mask == 0:
        return []
    if n_pool == 1:
        p = pool[0][1]
        return [p] if (p_slot_mask[p] & open_mask) else []
    n_avail = open_mask.bit_count()
    if n_avail == 1:
        best_p = -1
        best_neg = 0.0
        for neg_v, p in pool:
            if p_slot_mask[p] & open_mask:
                if best_p < 0 or neg_v < best_neg or (neg_v == best_neg and p < best_p):
                    best_p = p
                    best_neg = neg_v
        return [best_p] if best_p >= 0 else []
    if n_pool == 2 and n_avail >= 2:
        p0 = pool[0][1]
        p1 = pool[1][1]
        em0 = p_slot_mask[p0] & open_mask
        em1 = p_slot_mask[p1] & open_mask
        if em0 and em1:
            u = em0 | em1
            if u & (u - 1):
                return [p0, p1]
    elif n_pool <= n_avail:
        elig_items: list[tuple[int, int]] = []
        all_ok = True
        for _, p in pool:
            em = p_slot_mask[p] & open_mask
            if em == 0:
                all_ok = False
                break
            elig_items.append((em.bit_count(), em))
        if all_ok:
            elig_items.sort()
            rem_m = open_mask
            fit_all = True
            for _, em in elig_items:
                cand_m = em & rem_m
                if cand_m == 0:
                    fit_all = False
                    break
                rem_m ^= cand_m & -cand_m
            if fit_all:
                return [p for _, p in pool]

    pool.sort()
    free_mask = open_mask
    dead_mask = 0
    match_em = [0] * n_open
    selected: list[int] = []

    for _, p in pool:
        if free_mask == 0:
            break
        em = p_slot_mask[p] & open_mask
        cand = em & ~dead_mask
        if cand == 0:
            continue
        direct = cand & free_mask
        if direct:
            lsb = direct & -direct
            free_mask ^= lsb
            match_em[lsb.bit_length() - 1] = em
            selected.append(p)
            continue
        visited = 0

        def _aug(cur_em: int) -> bool:
            nonlocal visited, free_mask
            m_rem = cur_em & ~visited & ~dead_mask
            while m_rem:
                lsb_a = m_rem & -m_rem
                m_rem ^= lsb_a
                visited |= lsb_a
                sl_i = lsb_a.bit_length() - 1
                occ_em = match_em[sl_i]
                occ_free = occ_em & free_mask
                if occ_free:
                    flsb = occ_free & -occ_free
                    free_mask ^= flsb
                    match_em[flsb.bit_length() - 1] = occ_em
                    match_em[sl_i] = cur_em
                    return True
                if _aug(occ_em):
                    match_em[sl_i] = cur_em
                    return True
            return False

        if _aug(em):
            selected.append(p)
        else:
            dead_mask |= visited
    return selected


def _matroid_assign_slots(
    open_mask: int,
    n_open: int,
    p_slot_mask: list[int],
    items: list[tuple[float, int]],
) -> list[tuple[int, int]]:
    """Exact max-weight (transversal matroid) bipartite matching returning (slot_idx, p_idx) pairs."""
    if not items or open_mask == 0:
        return []
    items.sort()
    free_mask = open_mask
    dead_mask = 0
    match_em = [0] * n_open
    match_p = [-1] * n_open

    for _, p in items:
        if free_mask == 0:
            break
        em = p_slot_mask[p] & open_mask
        cand = em & ~dead_mask
        if cand == 0:
            continue
        direct = cand & free_mask
        if direct:
            lsb = direct & -direct
            free_mask ^= lsb
            sl_d = lsb.bit_length() - 1
            match_em[sl_d] = em
            match_p[sl_d] = p
            continue
        visited = 0

        def _aug(cur_p: int, cur_em: int) -> bool:
            nonlocal visited, free_mask
            m_rem = cur_em & ~visited & ~dead_mask
            while m_rem:
                lsb_a = m_rem & -m_rem
                m_rem ^= lsb_a
                visited |= lsb_a
                sl_i = lsb_a.bit_length() - 1
                occ_em = match_em[sl_i]
                occ_free = occ_em & free_mask
                if occ_free:
                    flsb = occ_free & -occ_free
                    free_mask ^= flsb
                    f_sl = flsb.bit_length() - 1
                    match_em[f_sl] = occ_em
                    match_p[f_sl] = match_p[sl_i]
                    match_em[sl_i] = cur_em
                    match_p[sl_i] = cur_p
                    return True
                if _aug(match_p[sl_i], occ_em):
                    match_em[sl_i] = cur_em
                    match_p[sl_i] = cur_p
                    return True
            return False

        if not _aug(p, em):
            dead_mask |= visited

    return [(sl_i, match_p[sl_i]) for sl_i in range(n_open) if match_p[sl_i] >= 0]


def simulate_optimal_slot_sharing(
    ctx: dict | None,
    open_slots: list[str],
    locked_sum: float,
    locked_pids: set[str],
    idx_sub: np.ndarray | None = None,
    cutoff_shift: float = 0.0,
) -> np.ndarray | None:
    """Simulate full-week optimal slot sharing (multi-day + staggered-tipoff swaps) for open_slots."""
    if ctx is None:
        return None
    n_tot = int(ctx["n_sims"])
    indices = idx_sub if idx_sub is not None else np.arange(n_tot, dtype=int)
    m = len(indices)
    locked_sum_f = float(locked_sum)
    if not open_slots:
        return np.full(m, locked_sum_f, dtype=float)

    # Sort slots by scarcity ascending so lowest set bit in any mask is always the tightest slot
    open_slots_sorted = sorted(
        open_slots,
        key=lambda sl: (len(SLOT_ELIGIBILITY.get(sl, SLOT_ELIGIBILITY["UTIL"])), sl),
    )

    rollout_cache: dict[tuple, np.ndarray] = ctx.setdefault("_rollout_cache", {})
    rkey = None
    if idx_sub is None:
        rkey = (
            tuple(open_slots_sorted),
            frozenset(locked_pids),
            round(float(cutoff_shift), 3),
        )
        cached_open = rollout_cache.get(rkey)
        if cached_open is not None:
            return cached_open if locked_sum_f == 0.0 else cached_open + locked_sum_f

    days_order: list[str] = ctx["days_order"]
    games_by_day = ctx["games_by_day"]
    player_positions: dict[str, tuple[str, ...]] = ctx["player_positions"]
    sim_scores = ctx["sim_scores"]
    sim_z = ctx["sim_z"]
    sim_plays = ctx["sim_plays"]
    obs_eta = ctx["obs_eta"]
    game_meta = ctx["game_meta"]
    rem_ev_cache = ctx["rem_ev_cache"]
    week_done_scores_ctx = ctx.get("week_done_scores") or {}

    # Integerize eligible players sorted alphabetically so p_idx preserves deterministic tie-breaks
    eligible_pids = sorted(p for p in player_positions if p not in locked_pids)
    n_elig = len(eligible_pids)
    pid_to_idx = {p: i for i, p in enumerate(eligible_pids)}
    p_bit = [1 << i for i in range(n_elig)]
    n_open = len(open_slots_sorted)
    p_slot_mask: list[int] = []
    for pid in eligible_pids:
        pos = player_positions[pid]
        sm = 0
        for i_sl, sl in enumerate(open_slots_sorted):
            if _can_play_slot(pos, sl):
                sm |= 1 << i_sl
        p_slot_mask.append(sm)
    full_open_mask = (1 << n_open) - 1

    init_fb_mask = 0
    init_fb_scores = [0.0] * n_elig
    for pid_wd, sc_wd in week_done_scores_ctx.items():
        p_i = pid_to_idx.get(pid_wd)
        if p_i is not None and float(sc_wd) > 0.0:
            init_fb_mask |= p_bit[p_i]
            init_fb_scores[p_i] = float(sc_wd)

    day_waves: list[list[tuple[float, list[tuple[int, str]]]]] = []
    day_all_games: list[dict[int, str]] = []
    for d in days_order:
        by_ts: dict[float, list[tuple[int, str]]] = defaultdict(list)
        all_g: dict[int, str] = {}
        for ts, pid, g in games_by_day[d]:
            if pid in locked_pids:
                continue
            p_idx = pid_to_idx[pid]
            gid = str(g["game_id"])
            by_ts[ts].append((p_idx, gid))
            all_g[p_idx] = gid
        day_waves.append(sorted(by_ts.items(), key=lambda x: x[0]))
        day_all_games.append(all_g)

    last_day_for_p = [-1] * n_elig
    for d_idx, all_g in enumerate(day_all_games):
        for p_idx in all_g:
            last_day_for_p[p_idx] = d_idx

    init_fb_evs = [init_fb_scores[i] for i in range(n_elig) if init_fb_mask & p_bit[i]]
    day_floors: list[float] = []
    n_days = len(days_order)
    for d_idx in range(n_days):
        if d_idx == n_days - 1:
            day_floors.append(0.0)
            continue
        future_evs = sorted(
            [rem_ev_cache.get((pid, d_idx + 1), 0.0) for pid in eligible_pids] + init_fb_evs,
            reverse=True,
        )
        future_evs = [v for v in future_evs if v > 0.0]
        if not future_evs:
            day_floors.append(0.0)
        else:
            marg_idx = min(n_open - 1, len(future_evs) - 1)
            bench_bonus = 1.0 if len(future_evs) > n_open else 0.0
            day_floors.append(max(0.0, float(future_evs[marg_idx]) + bench_bonus + float(cutoff_shift)))

    scores_l: dict[tuple[int, str], list[float]] = {}
    plays_l: dict[tuple[int, str], list[bool]] = {}
    z_l: dict[tuple[int, str], list[float]] = {}
    eta_l: dict[tuple[int, str], list[float]] = {}

    day_scores: list[list[list[float] | None]] = []
    day_plays: list[list[list[bool] | None]] = []
    day_z: list[list[list[float] | None]] = []
    day_eta: list[list[list[float] | None]] = []
    day_cuts: list[list[float]] = []

    for d_idx, all_g in enumerate(day_all_games):
        floor_d = day_floors[d_idx]
        ds: list[list[float] | None] = [None] * n_elig
        dp: list[list[bool] | None] = [None] * n_elig
        dz: list[list[float] | None] = [None] * n_elig
        de: list[list[float] | None] = [None] * n_elig
        dc = [0.0] * n_elig
        for p_idx, gid in all_g.items():
            key_i = (p_idx, gid)
            if key_i not in scores_l:
                raw_key = (eligible_pids[p_idx], gid)
                scores_l[key_i] = sim_scores[raw_key].tolist()
                plays_l[key_i] = sim_plays[raw_key].tolist()
                z_l[key_i] = sim_z[raw_key].tolist()
                eta_l[key_i] = obs_eta[raw_key].tolist()
            ds[p_idx] = scores_l[key_i]
            dp[p_idx] = plays_l[key_i]
            dz[p_idx] = z_l[key_i]
            de[p_idx] = eta_l[key_i]
            if d_idx < n_days - 1:
                dc[p_idx] = max(floor_d, rem_ev_cache.get((eligible_pids[p_idx], d_idx + 1), 0.0) + float(cutoff_shift))
        day_scores.append(ds)
        day_plays.append(dp)
        day_z.append(dz)
        day_eta.append(de)
        day_cuts.append(dc)

    single_wave_items: list[list[tuple[int, list[float], list[bool], float, float, int, bool]] | None] = []
    multi_wave_specs: list[
        list[
            tuple[
                list[tuple[bool, float, float, float, float, float] | None],
                list[tuple[int, int, list[bool], float]],
            ]
        ]
        | None
    ] = []

    for d_idx, waves in enumerate(day_waves):
        floor_d = day_floors[d_idx]
        if len(waves) <= 1:
            all_g = day_all_games[d_idx]
            if not all_g:
                single_wave_items.append([])
            else:
                dc = day_cuts[d_idx]
                single_wave_items.append([
                    (
                        p_idx,
                        scores_l[(p_idx, gid)],
                        plays_l[(p_idx, gid)],
                        game_meta[(eligible_pids[p_idx], gid)]["mu"] * game_meta[(eligible_pids[p_idx], gid)]["p_play"],
                        dc[p_idx],
                        p_bit[p_idx],
                        d_idx == last_day_for_p[p_idx],
                    )
                    for p_idx, gid in all_g.items()
                ])
            multi_wave_specs.append(None)
        else:
            single_wave_items.append(None)
            w_list = []
            seen_prev: list[tuple[int, str, float]] = []
            for wave_ts, wave_games in waves:
                obs_for_wave: list[tuple[bool, float, float, float, float, float] | None] = [None] * n_elig
                for p_c, gid_c, ts_c in seen_prev:
                    elapsed_min = (wave_ts - ts_c) / 60.0
                    f = min(1.0, max(0.0, elapsed_min / 135.0))
                    meta_c = game_meta[(eligible_pids[p_c], gid_c)]
                    sf = sqrt(f)
                    s1f = sqrt(max(0.0, 1.0 - f))
                    obs_for_wave[p_c] = (
                        f >= 0.99,
                        sf,
                        s1f,
                        meta_c["mu"],
                        meta_c["sd"] * sf,
                        meta_c["sd"] * s1f,
                    )
                g_items: list[tuple[int, int, list[bool], float]] = []
                for p_n, gid_n in wave_games:
                    meta_n = game_meta[(eligible_pids[p_n], gid_n)]
                    g_items.append(
                        (p_n, p_bit[p_n], plays_l[(p_n, gid_n)], _norm_e_max(meta_n["mu"], meta_n["sd"], floor_d))
                    )
                    seen_prev.append((p_n, gid_n, wave_ts))
                w_list.append((obs_for_wave, g_items))
            multi_wave_specs.append(w_list)

    open_totals = np.empty(m, dtype=float)
    sw_assign_cache: dict[tuple[int, int, int], list[tuple[int, int, int, bool, list[float], float]]] = {}
    last_day_idx = n_days - 1
    _erf = erf
    _exp = exp
    _inv_s2 = _INV_SQRT2
    _inv_s2pi = _INV_SQRT2PI

    for out_i, s in enumerate(indices):
        s_idx = int(s)
        open_mask = full_open_mask
        locked_p_mask = 0
        fb_mask = init_fb_mask
        fb_scores = init_fb_scores.copy() if init_fb_mask else None
        world_sum = 0.0

        for d_idx in range(n_days):
            if open_mask == 0:
                break
            sw_items = single_wave_items[d_idx]
            is_last = d_idx == last_day_idx

            # Single-wave day: mu_eff is constant across worlds, cache directly by (d_idx, open_mask, play_mask)
            if sw_items is not None:
                if not is_last:
                    if not sw_items:
                        continue
                    play_mask = 0
                    for i_sw, sw_it in enumerate(sw_items):
                        if not (locked_p_mask & sw_it[5]) and sw_it[2][s_idx]:
                            play_mask |= 1 << i_sw
                    if play_mask:
                        sw_key = (d_idx, open_mask, play_mask)
                        sw_res = sw_assign_cache.get(sw_key)
                        if sw_res is None:
                            c_items: list[tuple[float, int]] = []
                            pm = play_mask
                            while pm:
                                lsb = pm & -pm
                                sw_it = sw_items[lsb.bit_length() - 1]
                                c_items.append((-sw_it[3], sw_it[0]))
                                pm ^= lsb
                            by_p = {it[0]: it for it in sw_items}
                            sw_res = []
                            for sl_i, p_idx in _matroid_assign_slots(open_mask, n_open, p_slot_mask, c_items):
                                it_p = by_p[p_idx]
                                sw_res.append((sl_i, p_idx, it_p[5], it_p[6], it_p[1], it_p[4]))
                            if len(sw_assign_cache) >= 4096:
                                sw_assign_cache.clear()
                            sw_assign_cache[sw_key] = sw_res
                        for sl_i, p_idx, pb_i, is_p_last, slist, cut in sw_res:
                            sc = slist[s_idx]
                            if sc >= cut:
                                open_mask ^= 1 << sl_i
                                locked_p_mask |= pb_i
                                fb_mask &= ~pb_i
                                if sc > 0.0:
                                    world_sum += sc
                            elif is_p_last and sc > 0.0:
                                if fb_scores is None:
                                    fb_scores = [0.0] * n_elig
                                fb_scores[p_idx] = sc
                                fb_mask |= pb_i
                else:
                    avail_fb = fb_mask & ~locked_p_mask
                    if avail_fb == 0:
                        if sw_items:
                            play_mask = 0
                            for i_sw, sw_it in enumerate(sw_items):
                                if not (locked_p_mask & sw_it[5]) and sw_it[2][s_idx]:
                                    play_mask |= 1 << i_sw
                            if play_mask:
                                sw_key = (d_idx, open_mask, play_mask)
                                sw_res = sw_assign_cache.get(sw_key)
                                if sw_res is None:
                                    c_items = []
                                    pm = play_mask
                                    while pm:
                                        lsb = pm & -pm
                                        sw_it = sw_items[lsb.bit_length() - 1]
                                        c_items.append((-sw_it[3], sw_it[0]))
                                        pm ^= lsb
                                    by_p = {it[0]: it for it in sw_items}
                                    sw_res = []
                                    for sl_i, p_idx in _matroid_assign_slots(open_mask, n_open, p_slot_mask, c_items):
                                        it_p = by_p[p_idx]
                                        sw_res.append((sl_i, p_idx, it_p[5], it_p[6], it_p[1], it_p[4]))
                                    if len(sw_assign_cache) >= 4096:
                                        sw_assign_cache.clear()
                                    sw_assign_cache[sw_key] = sw_res
                                for sl_i, p_idx, pb_i, _, slist, _ in sw_res:
                                    sc = slist[s_idx]
                                    open_mask ^= 1 << sl_i
                                    locked_p_mask |= pb_i
                                    fb_mask &= ~pb_i
                                    if sc > 0.0:
                                        world_sum += sc
                    else:
                        assert fb_scores is not None
                        c_items = []
                        if sw_items:
                            for sw_it in sw_items:
                                if not (locked_p_mask & sw_it[5]) and sw_it[2][s_idx]:
                                    c_items.append((-sw_it[3], sw_it[0]))
                        m_fb = avail_fb
                        while m_fb:
                            lsb = m_fb & -m_fb
                            p_fb = lsb.bit_length() - 1
                            if p_slot_mask[p_fb] & open_mask:
                                c_items.append((-fb_scores[p_fb], p_fb))
                            m_fb ^= lsb
                        if c_items:
                            d_scores_last = day_scores[d_idx]
                            for sl_i, p_idx in _matroid_assign_slots(open_mask, n_open, p_slot_mask, c_items):
                                pb_i = p_bit[p_idx]
                                open_mask ^= 1 << sl_i
                                locked_p_mask |= pb_i
                                if avail_fb & pb_i:
                                    world_sum += fb_scores[p_idx]
                                    fb_mask &= ~pb_i
                                else:
                                    sc = d_scores_last[p_idx][s_idx]  # type: ignore[index]
                                    if sc > 0.0:
                                        world_sum += sc
                continue

            # Multiple tipoff waves today: staggered-tipoff swaps + tightest-slot locking
            floor = day_floors[d_idx]
            d_scores = day_scores[d_idx]
            d_plays = day_plays[d_idx]
            d_z = day_z[d_idx]
            d_eta = day_eta[d_idx]
            d_cuts = day_cuts[d_idx]
            w_specs = multi_wave_specs[d_idx]
            assert w_specs is not None

            occ: list[int] = []
            started_mask = 0
            occ_fb_mask = 0
            if is_last:
                avail_fb = fb_mask & ~locked_p_mask
                if avail_fb and fb_scores is not None:
                    occ_fb_mask = avail_fb
                    m_fb = avail_fb
                    while m_fb:
                        lsb = m_fb & -m_fb
                        occ.append(lsb.bit_length() - 1)
                        m_fb ^= lsb

            for obs_for_wave, g_items in w_specs:
                new_items: list[tuple[float, int]] = []
                for p_n, pb_n, plist_n, val_new in g_items:
                    if not (locked_p_mask & pb_n) and not (started_mask & pb_n) and plist_n[s_idx]:
                        new_items.append((-val_new, p_n))
                if not new_items:
                    # Without new eligible players, current feasible occupied set stays occupied
                    continue

                pool_items = new_items
                for p_c in occ:
                    if occ_fb_mask & p_bit[p_c]:
                        assert fb_scores is not None
                        val_keep = fb_scores[p_c]
                    else:
                        obs_t = obs_for_wave[p_c]
                        assert obs_t is not None
                        is_done, sf, s1f, mu_c, sd_sf, rem_sd = obs_t
                        if is_done:
                            sc_c = d_scores[p_c][s_idx]  # type: ignore[index]
                            val_keep = sc_c if sc_c >= floor else floor
                        elif not d_plays[p_c][s_idx]:  # type: ignore[index]
                            val_keep = floor
                        else:
                            z_obs = sf * d_z[p_c][s_idx] + s1f * d_eta[p_c][s_idx]  # type: ignore[index]
                            cond_mu = mu_c + sd_sf * z_obs
                            if rem_sd < 0.25:
                                val_keep = cond_mu if cond_mu >= floor else floor
                            else:
                                zc = (cond_mu - floor) / rem_sd
                                if zc >= 6.0:
                                    val_keep = cond_mu
                                elif zc <= -6.0:
                                    val_keep = floor
                                else:
                                    phi = 0.5 * (1.0 + _erf(zc * _inv_s2))
                                    pdf = _exp(-0.5 * zc * zc) * _inv_s2pi
                                    val_keep = cond_mu * phi + floor * (1.0 - phi) + rem_sd * pdf
                    pool_items.append((-val_keep, p_c))

                new_occ = _matroid_select_pidxs(open_mask, n_open, p_slot_mask, pool_items)
                for p_sel in new_occ:
                    if not (occ_fb_mask & p_bit[p_sel]):
                        started_mask |= p_bit[p_sel]
                occ = new_occ

            if not occ:
                continue
            if is_last and occ_fb_mask and fb_scores is not None and len(occ) > open_mask.bit_count():
                occ = _matroid_select_pidxs(open_mask, n_open, p_slot_mask, [(-fb_scores[p_c], p_c) for p_c in occ])

            to_lock: list[tuple[int, float]] = []
            for p_idx in occ:
                pb_i = p_bit[p_idx]
                if occ_fb_mask & pb_i:
                    assert fb_scores is not None
                    to_lock.append((p_idx, fb_scores[p_idx]))
                else:
                    sc = d_scores[p_idx][s_idx]  # type: ignore[index]
                    if is_last or sc >= d_cuts[p_idx]:
                        to_lock.append((p_idx, sc))
                    elif d_idx == last_day_for_p[p_idx] and sc > 0.0:
                        if fb_scores is None:
                            fb_scores = [0.0] * n_elig
                        fb_scores[p_idx] = sc
                        fb_mask |= pb_i

            n_lock = len(to_lock)
            if n_lock == 1:
                p_idx, sc = to_lock[0]
                cand_m = p_slot_mask[p_idx] & open_mask
                if cand_m:
                    open_mask ^= cand_m & -cand_m
                    pb_i = p_bit[p_idx]
                    locked_p_mask |= pb_i
                    fb_mask &= ~pb_i
                    if sc > 0.0:
                        world_sum += sc
            elif n_lock > 1:
                sc_by_p = {p_idx: sc for p_idx, sc in to_lock}
                for sl_i, p_idx in _matroid_assign_slots(
                    open_mask, n_open, p_slot_mask, [(-sc, p_idx) for p_idx, sc in to_lock]
                ):
                    open_mask ^= 1 << sl_i
                    pb_i = p_bit[p_idx]
                    locked_p_mask |= pb_i
                    fb_mask &= ~pb_i
                    sc = sc_by_p[p_idx]
                    if sc > 0.0:
                        world_sum += sc

        rem_fb = fb_mask & ~locked_p_mask
        if open_mask and rem_fb and fb_scores is not None:
            fb_items: list[tuple[float, int]] = []
            m_fb = rem_fb
            while m_fb:
                lsb = m_fb & -m_fb
                p_fb = lsb.bit_length() - 1
                if p_slot_mask[p_fb] & open_mask:
                    fb_items.append((-fb_scores[p_fb], p_fb))
                m_fb ^= lsb
            if fb_items:
                for sl_i, p_fb in _matroid_assign_slots(open_mask, n_open, p_slot_mask, fb_items):
                    open_mask ^= 1 << sl_i
                    locked_p_mask |= p_bit[p_fb]
                    world_sum += fb_scores[p_fb]

        open_totals[out_i] = world_sum

    if rkey is not None:
        rollout_cache[rkey] = open_totals
    return open_totals if locked_sum_f == 0.0 else open_totals + locked_sum_f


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
    played_games: list[dict] = field(default_factory=list)
    locked_score_override: float | None = None
    player_age: float | None = None
    avail_rate: float | None = None
    early_exit_rate: float = 0.025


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


def compute_game_play_prob(
    injury_status: str | None,
    *,
    age: float | None = None,
    is_b2b: float = 0.0,
    games_last_7d: float = 3.0,
    avail_rate: float | None = None,
    height_in: float | None = None,
    bmi: float | None = None,
    injury_body_part: str | None = None,
) -> float:
    """Player-specific game availability probability anchored on Sleeper injury tier."""
    base_p = _p_play_from_injury(injury_status)
    if base_p <= 0.0:
        return 0.0
    if base_p >= 1.0:
        return 1.0

    delta = 0.0
    if avail_rate is not None:
        delta += 2.05 * (float(avail_rate) - 0.85)
    b2b_flag = 1.0 if float(is_b2b or 0.0) >= 0.5 else 0.0
    if b2b_flag > 0.0:
        delta -= 0.44
        if age is not None:
            delta -= 0.086 * max(0.0, float(age) - 24.0)
    if age is not None:
        delta -= 0.034 * max(0.0, float(age) - 28.0)
    if games_last_7d is not None:
        delta -= 0.041 * max(0.0, float(games_last_7d) - 3.0)
    if height_in is not None:
        delta -= 0.033 * max(0.0, float(height_in) - 80.0)
    if bmi is not None:
        delta -= 0.018 * max(0.0, float(bmi) - 25.0)
    if injury_body_part and injury_status in {"Doubtful", "DTD", "Questionable", "GTD", "Probable"}:
        bp = str(injury_body_part).lower()
        if any(kw in bp for kw in _SOFT_TISSUE_BODY_PARTS):
            delta -= 0.18

    if abs(delta) < 1e-9:
        return base_p

    logit_p = log(base_p / (1.0 - base_p)) + delta
    p_out = 1.0 / (1.0 + exp(-max(-10.0, min(10.0, logit_p))))
    if injury_status == "Doubtful":
        return float(np.clip(p_out, 0.08, 0.35))
    if injury_status in {"DTD", "Questionable", "GTD"}:
        return float(np.clip(p_out, 0.35, 0.80))
    if injury_status == "Probable":
        return float(np.clip(p_out, 0.65, 0.96))
    return float(np.clip(p_out, 0.72, 0.985))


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
    """Build v6.2 live features and predict remaining games once for a player set."""
    player_team_map: dict[str, str] = {}
    player_pos_map: dict[str, str] = {}
    player_inj_map: dict[str, str | None] = {}
    for pid in player_ids:
        info = snapshot.players_db.get(pid)
        if info:
            player_team_map[info.player_key] = info.team
            player_pos_map[info.player_key] = _pos_bucket_from_sleeper(info.fantasy_positions)
            player_inj_map[info.player_key] = info.injury_status

    bio_map = build_player_bio_map_from_db(snapshot.players_db)
    feat_df = build_live_player_features(
        history_df=history_df,
        upcoming_games_df=rem_sched,
        player_team_map=player_team_map,
        injured_out_keys_by_team=snapshot.injured_out_keys_by_team,
        scoring=snapshot.scoring_settings,
        player_pos_map=player_pos_map,
        player_bio_map=bio_map,
    )

    preds_by_key: dict[str, list[dict]] = {}
    tipoff_by_gid: dict[str, str] = {}
    if len(rem_sched) > 0 and "tipoff_utc" in rem_sched.columns:
        tipoff_by_gid = dict(
            zip(rem_sched["game_id"].astype(str), rem_sched["tipoff_utc"].fillna("").astype(str))
        )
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
            inj_status = player_inj_map.get(pk)
            rows_list: list[dict] = []
            for r in grp.itertuples(index=False):
                b2b_v = float(getattr(r, "is_b2b", 0.0))
                g7d_v = float(getattr(r, "games_last_7d", 3.0))
                p_age_v = float(getattr(r, "player_age", 25.5))
                p_ht_v = float(getattr(r, "player_height_in", 78.5))
                p_bmi_v = float(getattr(r, "player_bmi", 24.5))
                avail_v = float(getattr(r, "player_avail_rate", 0.85))
                ee_v = float(getattr(r, "player_early_exit_rate", 0.025))
                bp_v = getattr(r, "injury_body_part", None)
                p_play_v = compute_game_play_prob(
                    inj_status,
                    age=p_age_v,
                    is_b2b=b2b_v,
                    games_last_7d=g7d_v,
                    avail_rate=avail_v,
                    height_in=p_ht_v,
                    bmi=p_bmi_v,
                    injury_body_part=bp_v,
                )
                rows_list.append(
                    {
                        "game_id": str(r.game_id),
                        "date": str(r.game_date.date()),
                        "tipoff_utc": tipoff_by_gid.get(str(r.game_id), ""),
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
                        "is_b2b": b2b_v,
                        "games_last_7d": g7d_v,
                        "player_age": p_age_v,
                        "player_height_in": p_ht_v,
                        "player_bmi": p_bmi_v,
                        "avail_rate": avail_v,
                        "early_exit_rate": ee_v,
                        "injury_body_part": bp_v,
                        "p_play": p_play_v,
                    }
                )
            preds_by_key[pk] = rows_list
    return preds_by_key


def _build_remaining_schedule(
    week_schedule_df: pd.DataFrame,
    hist_wk: pd.DataFrame,
    week_player_games: Mapping[str, list[dict]] | None = None,
) -> tuple[
    pd.DataFrame,
    dict[tuple[str, str, str], tuple[bool, str]],
    dict[tuple[str, str], tuple[bool, str]],
]:
    """Filter incomplete week games excluding games already logged in history or Sleeper stats."""
    sched_meta_exact: dict[tuple[str, str, str], tuple[bool, str]] = {}
    sched_meta_dt_tm: dict[tuple[str, str], tuple[bool, str]] = {}
    if len(week_schedule_df) > 0:
        for _, srow in week_schedule_df.iterrows():
            d_str = pd.Timestamp(srow["game_date"]).strftime("%Y-%m-%d")
            tm = str(srow.get("team") or "").strip().upper()
            opp = str(srow.get("opponent") or "").strip().upper()
            gid = str(srow.get("game_id") or "")
            is_home = bool(float(srow.get("home", 1.0)))
            if tm:
                sched_meta_dt_tm.setdefault((d_str, tm), (is_home, gid))
                if opp:
                    sched_meta_exact.setdefault((d_str, tm, opp), (is_home, gid))

    played_game_ids: set[str] = (
        set(hist_wk["game_id"].astype(str))
        if (len(hist_wk) > 0 and "game_id" in hist_wk.columns)
        else set()
    )
    if week_player_games:
        for g_list in week_player_games.values():
            for sg in g_list:
                d_str = str(sg.get("date") or "")[:10]
                tm = str(sg.get("team") or "").strip().upper()
                opp = str(sg.get("opponent") or "").strip().upper()
                meta = sched_meta_exact.get((d_str, tm, opp)) or sched_meta_dt_tm.get((d_str, tm))
                if meta and meta[1]:
                    played_game_ids.add(meta[1])

    if "game_id" in week_schedule_df.columns and played_game_ids:
        rem_sched = week_schedule_df[
            (~week_schedule_df["completed"])
            & (~week_schedule_df["game_id"].astype(str).isin(played_game_ids))
        ].copy()
    else:
        rem_sched = week_schedule_df[~week_schedule_df["completed"]].copy()
    return rem_sched, sched_meta_exact, sched_meta_dt_tm


def analyze_team_week(
    team: TeamState,
    snapshot: LeagueSnapshot,
    history_df: pd.DataFrame,
    week_schedule_df: pd.DataFrame,
    model: LockInHybridModel,
    locked_overrides: Mapping[str, bool] | None = None,
    locked_slots: Mapping[str, str] | None = None,
    locked_scores: Mapping[str, float] | None = None,
    n_sims: int = 40_000,
    seed: int = 2026,
    game_shock_map: Mapping[str, np.ndarray] | None = None,
    precomputed_preds_by_key: Mapping[str, list[dict]] | None = None,
    include_auto_open_locks: bool = False,
    slot_sims: int = CANONICAL_SLOT_SIMS,
) -> dict:
    """Project all rostered players using v6 skew-matched correlated DP & optimal lineup."""
    rng = np.random.default_rng(seed + team.roster_id)
    overrides = locked_overrides or {}
    slot_overrides = locked_slots or {}
    score_overrides = locked_scores or {}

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
    hist_dt = pd.to_datetime(history_df["game_date"]).dt.normalize()
    if len(week_schedule_df) > 0:
        hist_wk = history_df[(hist_dt >= week_start.normalize()) & (hist_dt <= week_end.normalize())].copy()
    else:
        hist_wk = history_df[hist_dt >= week_start.normalize()].copy()
    played_by_key: dict[str, list[float]] = {}
    played_dates_by_key: dict[str, list[pd.Timestamp]] = {}
    played_games_by_key: dict[str, list[dict]] = {}
    played_game_ids: set[str] = set()
    if len(hist_wk) > 0:
        hist_wk["fpts"] = calc_fpts_vec(hist_wk, scoring=snapshot.scoring_settings)
        hist_wk["_game_dt"] = pd.to_datetime(hist_wk["game_date"]).dt.normalize()
        if "game_id" in hist_wk.columns:
            played_game_ids = set(hist_wk["game_id"].astype(str))
        for pk, grp in hist_wk.sort_values("game_date").groupby("player_key"):
            grp_sorted = grp.sort_values("_game_dt")
            played_by_key[pk] = [float(x) for x in grp_sorted["fpts"].tolist()]
            played_dates_by_key[pk] = [pd.Timestamp(x) for x in grp_sorted["_game_dt"].tolist()]
            seen_gids: set[str] = set()
            g_list: list[dict] = []
            for idx_row in range(len(grp_sorted)):
                row = grp_sorted.iloc[idx_row]
                gid = str(row["game_id"]) if "game_id" in grp_sorted.columns and pd.notna(row["game_id"]) else ""
                if gid and gid in seen_gids:
                    continue
                if gid:
                    seen_gids.add(gid)
                gdt = pd.Timestamp(row["_game_dt"])
                opp = str(row["opponent"]) if "opponent" in grp_sorted.columns and pd.notna(row["opponent"]) else "OPP"
                home_val = row["home"] if "home" in grp_sorted.columns and pd.notna(row["home"]) else 1.0
                lbl = f"{gdt.strftime('%m/%d')} {'vs' if bool(float(home_val)) else '@'} {opp}"
                g_list.append(
                    {
                        "game_id": gid,
                        "date": gdt.strftime("%Y-%m-%d"),
                        "label": lbl,
                        "fpts": round(float(row["fpts"]), 1),
                    }
                )
            played_games_by_key[pk] = g_list

    snapshot_wk_games: Mapping[str, list[dict]] = getattr(snapshot, "week_player_games", None) or {}
    rem_sched, sched_meta_exact, sched_meta_dt_tm = _build_remaining_schedule(
        week_schedule_df, hist_wk, snapshot_wk_games
    )
    week_has_rem_games = len(rem_sched) > 0
    # NBA league day rolls over at ~6:00 AM ET / 3:00 AM PT (UTC - 11h),
    # keeping late West Coast games and Sleeper stat updates on the active NBA slate date.
    nba_today = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=11)).tz_localize(None).normalize()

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
    open_pass_stats: dict[str, dict[str, Any]] = {}
    reserve_set = set(team.reserve)

    for pid in team.players:
        info = snapshot.players_db.get(pid)
        if not info:
            continue
        pk = info.player_key
        sleeper_pts = float(team.players_points.get(pid, 0.0))
        rem_games = [dict(g) for g in preds_by_key.get(pk, [])]
        p_play_val = _p_play_from_injury(info.injury_status)

        sl_games_raw = snapshot_wk_games.get(pid) or []
        if sl_games_raw:
            player_played_games: list[dict] = []
            played_scores = []
            played_dates = []
            for sg in sl_games_raw:
                d_str = str(sg.get("date") or "")[:10]
                if not d_str:
                    continue
                tm = str(sg.get("team") or info.team or "").strip().upper()
                opp = str(sg.get("opponent") or "OPP").strip().upper()
                meta = sched_meta_exact.get((d_str, tm, opp)) or sched_meta_dt_tm.get((d_str, tm))
                is_home = meta[0] if meta is not None else True
                espn_gid = meta[1] if (meta is not None and meta[1]) else str(sg.get("game_id") or "")
                gdt = pd.Timestamp(d_str).normalize()
                lbl = f"{gdt.strftime('%m/%d')} {'vs' if is_home else '@'} {opp}"
                fpts_val = round(float(sg.get("fpts", 0.0)), 1)
                player_played_games.append(
                    {
                        "game_id": espn_gid,
                        "date": d_str,
                        "label": lbl,
                        "fpts": fpts_val,
                    }
                )
                played_scores.append(fpts_val)
                played_dates.append(gdt)
        else:
            player_played_games = played_games_by_key.get(pk, [])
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
        locked_score_ov = (
            float(score_overrides[pid])
            if (user_locked is True and pid in score_overrides and score_overrides[pid] is not None)
            else None
        )
        last_game_is_prior_day = bool(played_dates and played_dates[-1] < nba_today)
        locked_before_prior_day = False
        if (
            can_lock_prior
            and locked_score_ov is None
            and sleeper_pts > 0.0
            and len(played_scores) >= 3
            and len(played_dates) >= 2
            and played_dates[-2] < nba_today
        ):
            matches_last_3 = abs(sleeper_pts - played_scores[-1]) <= 0.25
            matches_prev_3 = abs(sleeper_pts - played_scores[-2]) <= 0.25
            matches_older_3 = any(abs(sleeper_pts - s) <= 0.25 for s in played_scores[:-2])
            if matches_older_3 and not matches_last_3 and not matches_prev_3:
                locked_before_prior_day = True

        same_day_lag = False
        if (
            can_lock_prior
            and played_scores
            and not last_game_is_prior_day
            and locked_score_ov is None
            and not locked_before_prior_day
        ):
            if sleeper_pts == 0.0:
                same_day_lag = True
            elif len(played_scores) >= 2 and len(rem_games) > 0:
                matches_last = abs(sleeper_pts - played_scores[-1]) <= 0.25
                matches_prev = abs(sleeper_pts - played_scores[-2]) <= 0.25
                if matches_prev and not matches_last and played_scores[-1] > sleeper_pts + 0.25:
                    same_day_lag = True
        eff_sleeper_pts = (
            locked_score_ov
            if locked_score_ov is not None
            else (played_scores[-1] if same_day_lag else sleeper_pts)
        )

        if user_locked is True:
            status = "LOCKED_USER"
        elif not can_lock_prior:
            # Bench players and post-game waiver pickups cannot retroactively lock prior scores.
            if len(rem_games) > 0:
                status = "OUT" if p_play_val == 0.0 else "UPCOMING"
            else:
                status = "OUT"
        elif user_locked is False and len(rem_games) > 0:
            status = "PLAYED_OPEN" if (eff_sleeper_pts > 0 or played_scores) else "UPCOMING"
        elif len(rem_games) == 0:
            status = "WEEK_DONE" if week_has_rem_games else "FINAL"
        elif len(played_scores) >= 2 and sleeper_pts > 0:
            matches_last = abs(sleeper_pts - played_scores[-1]) <= 0.25
            matches_earlier = any(abs(sleeper_pts - s) <= 0.25 for s in played_scores[:-1])
            status = (
                "LOCKED_EARLIER"
                if (
                    locked_before_prior_day
                    or (matches_earlier and not matches_last and last_game_is_prior_day)
                )
                else "PLAYED_OPEN"
            )
        elif eff_sleeper_pts > 0:
            status = "PLAYED_OPEN"
        elif p_play_val == 0.0 and eff_sleeper_pts == 0.0:
            status = "OUT"
        else:
            status = "UPCOMING"

        if status in {"FINAL", "WEEK_DONE", "LOCKED_EARLIER", "LOCKED_USER"}:
            draws = np.full(n_sims, eff_sleeper_pts, dtype=float)
            ev_total = eff_sleeper_pts
            ev_cutoff_next = None
            rec = "KEEP" if status == "WEEK_DONE" else "LOCKED"
        elif status == "OUT" or not rem_games:
            eff_pts = eff_sleeper_pts if (can_lock_prior or user_locked is True) else 0.0
            draws = np.full(n_sims, eff_pts, dtype=float)
            ev_total = eff_pts
            ev_cutoff_next = None
            rec = "INELIGIBLE" if (not can_lock_prior and user_locked is not True) else "OUT"
        else:
            g_triples = [(g["mu"], g["down_sd"], g["up_sd"]) for g in rem_games]
            shocks = [game_shock_map.get(g["game_id"]) for g in rem_games] if game_shock_map else None
            p_list = [float(g.get("p_play", p_play_val)) for g in rem_games]
            b2b_list = [float(g.get("is_b2b", 0.0)) for g in rem_games]
            pl_ee_rate = float(rem_games[0].get("early_exit_rate", 0.025))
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
                is_b2b_flags=b2b_list,
                early_exit_prob=pl_ee_rate,
                injury_status=info.injury_status,
            )
            for idx_g, g_dict in enumerate(rem_games):
                g_dict["ev_cutoff"] = (
                    round(float(V[idx_g + 1]), 1) if (idx_g + 1) < len(V) else None
                )
            ev_rem = float(V[0])
            if status == "PLAYED_OPEN":
                rem_arr = np.asarray(rem_draws, dtype=float)
                open_pass_draws[pid] = rem_draws
                open_pass_ev[pid] = ev_rem
                if rem_arr.size > 0:
                    p_beat_cur = float(np.clip(np.mean(rem_arr > float(eff_sleeper_pts)), 0.0, 1.0))
                    pass_p10 = int(round(float(np.percentile(rem_arr, 10))))
                    pass_p50 = round(float(np.percentile(rem_arr, 50)), 1)
                    pass_p90 = int(round(float(np.percentile(rem_arr, 90))))
                    open_pass_stats[pid] = {
                        "pass_ev": round(float(ev_rem), 1),
                        "pass_p10": pass_p10,
                        "pass_p50": pass_p50,
                        "pass_p90": pass_p90,
                        "pass_ev_range": f"{pass_p10}–{pass_p90}",
                        "prob_beat_current": round(p_beat_cur, 4),
                        "prob_beat_current_pct": round(p_beat_cur * 100.0, 1),
                    }
                    if player_played_games:
                        player_played_games = [
                            {
                                **pg,
                                "prob_beat_pct": round(
                                    float(np.clip(np.mean(rem_arr > float(pg.get("fpts", 0.0))), 0.0, 1.0)) * 100.0,
                                    1,
                                ),
                            }
                            for pg in player_played_games
                        ]
                if eff_sleeper_pts >= ev_rem:
                    draws = np.full(n_sims, eff_sleeper_pts, dtype=float)
                    ev_total = eff_sleeper_pts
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

        pl_age = float(rem_games[0]["player_age"]) if (rem_games and rem_games[0].get("player_age") is not None) else info.age
        pl_avail = float(rem_games[0]["avail_rate"]) if (rem_games and rem_games[0].get("avail_rate") is not None) else None
        pl_ee = float(rem_games[0]["early_exit_rate"]) if (rem_games and rem_games[0].get("early_exit_rate") is not None) else 0.025

        plans[pid] = PlayerWeekPlan(
            player_id=pid,
            player_name=info.full_name,
            player_key=pk,
            team=info.team,
            positions=info.fantasy_positions,
            injury_status=info.injury_status,
            slot="IR" if pid in reserve_set else "BN",
            status=status,
            sleeper_score=eff_sleeper_pts,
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
            played_games=player_played_games,
            locked_score_override=locked_score_ov,
            player_age=pl_age,
            avail_rate=pl_avail,
            early_exit_rate=pl_ee,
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

    slot_sharing_ctx = build_slot_sharing_context(
        plans=plans,
        game_shock_map=game_shock_map,
        n_sims=n_sims,
        seed=seed + team.roster_id,
        slot_sims=slot_sims,
    )
    slot_eval_draws: np.ndarray | None = None
    if slot_sharing_ctx is not None:
        active_slots_all = [s for s in snapshot.roster_positions if s not in {"BN", "IR", "TAXI"}]
        open_slots_now, locked_sum_now, locked_pids_now, _, _ = _resolve_base_lock_state(
            plans,
            active_slots_all,
            effective_pinned_slots,
            must_start_pids,
            reserve_set,
        )
        if include_auto_open_locks:
            auto_cands = [
                pid
                for pid, pl in plans.items()
                if pid not in locked_pids_now
                and pl.status == "PLAYED_OPEN"
                and pl.can_lock_prior
                and pl.ev_cutoff_next is not None
                and pl.sleeper_score >= pl.ev_cutoff_next
            ]
            if auto_cands and open_slots_now:
                rem_after_auto_pool = [
                    q
                    for q in plans
                    if q not in locked_pids_now
                    and q not in reserve_set
                    and q not in auto_cands
                ]
                chosen_auto, rem_after_auto = _assign_tightest_collision_free_slots(
                    auto_cands, open_slots_now, plans, remaining_pids=rem_after_auto_pool
                )
                if chosen_auto is not None and rem_after_auto is not None:
                    open_slots_now = rem_after_auto
                    for _, apid in chosen_auto:
                        locked_sum_now += float(plans[apid].sleeper_score)
                        locked_pids_now.add(apid)
        shared_sub = simulate_optimal_slot_sharing(
            slot_sharing_ctx,
            open_slots_now,
            locked_sum_now,
            locked_pids_now,
            idx_sub=None,
        )
        if shared_sub is not None and len(shared_sub) > 0:
            slot_eval_draws = np.asarray(shared_sub, dtype=float)
            total_draws = _expand_slot_draws(slot_eval_draws, n_sims)

    stats_draws = slot_eval_draws if slot_eval_draws is not None else total_draws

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
        "open_pass_stats": open_pass_stats,
        "slot_sharing_ctx": slot_sharing_ctx,
        "slot_eval_draws": slot_eval_draws,
        "win_cutoff_shift": 0.0,
        "total_draws": total_draws,
        "mean": float(np.mean(stats_draws)),
        "sd": float(np.std(stats_draws)),
        "p10": float(np.percentile(stats_draws, 10)),
        "p90": float(np.percentile(stats_draws, 90)),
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
    opp_arr = np.asarray(opp_tot, dtype=float) if opp_tot is not None else None
    opp_sub = (
        opp_arr[idx_sub]
        if opp_arr is not None and len(opp_arr) >= n_tot
        else None
    )

    active_slots = [s for s in roster_positions if s not in {"BN", "IR", "TAXI"}]
    non_ir_pids = [pid for pid in team.players if pid in plans and pid not in reserve_set]

    _, _, _, base_pinned, other_must_start_all = _resolve_base_lock_state(
        plans,
        active_slots,
        my_res.get("effective_pinned_slots") or {},
        my_res.get("must_start_pids") or [],
        reserve_set,
        exclude_pid=target_pid,
    )

    elig_slots = eligible_slots_for_player(target_plan.positions, roster_positions)
    options: list[dict] = []

    for slot_cand in elig_slots:
        avail = list(active_slots)
        pinned_sum_val = 0.0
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
            pinned_sum_val += float(p_val)
        pinned_sum = np.full(len(idx_sub), pinned_sum_val, dtype=float)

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
            avail_sorted = sorted(
                avail,
                key=lambda sl: (len(SLOT_ELIGIBILITY.get(sl, SLOT_ELIGIBILITY["UTIL"])), sl),
            )
            rem_slot_masks: list[int] = []
            for q in rem_pids:
                fpos = {str(x).upper() for x in rem_pos[q]}
                sm = 0
                for i_sl, sl in enumerate(avail_sorted):
                    alw = SLOT_ELIGIBILITY.get(sl, SLOT_ELIGIBILITY["UTIL"])
                    if sl == "UTIL" or (fpos & alw):
                        sm |= 1 << i_sl
                rem_slot_masks.append(sm)
            open_mask_rec = (1 << n_s) - 1
            mat_draws_l = [plans[q].draws[idx_sub].tolist() for q in rem_pids]
            must_add = [1e4 if q in must_rem else 0.0 for q in rem_pids]
            non_static_flags = [q not in static_starter_set for q in rem_pids]
            dyn_tot = pinned_sum.copy()
            bench_rescue_hits = 0

            for s_idx in range(len(idx_sub)):
                pool_s = [(-(mat_draws_l[j][s_idx] + must_add[j]), j) for j in range(n_p)]
                chosen_js = _matroid_select_pidxs(open_mask_rec, n_s, rem_slot_masks, pool_s)
                if chosen_js:
                    add_sum = 0.0
                    rescued = False
                    for j in chosen_js:
                        add_sum += mat_draws_l[j][s_idx]
                        if non_static_flags[j]:
                            rescued = True
                    dyn_tot[s_idx] += add_sum
                    if rescued:
                        bench_rescue_hits += 1
            bench_rescue_pct = 100.0 * bench_rescue_hits / max(1, len(idx_sub))
        else:
            dyn_tot = pinned_sum.copy()
            bench_rescue_pct = 0.0

        slot_ctx = my_res.get("slot_sharing_ctx")
        cutoff_shift = float(my_res.get("win_cutoff_shift", 0.0))
        if slot_ctx is not None:
            m_slot = int(slot_ctx["n_sims"])
            opp_slot = opp_arr[:m_slot] if (opp_arr is not None and len(opp_arr) >= m_slot) else None
            shared_dyn = simulate_optimal_slot_sharing(
                slot_ctx,
                avail,
                pinned_sum_val,
                pinned_pids,
                idx_sub=None,
                cutoff_shift=cutoff_shift,
            )
        else:
            opp_slot = opp_sub
            shared_dyn = None

        if shared_dyn is not None:
            flex_ev = float(np.mean(shared_dyn))
            flex_p10 = float(np.percentile(shared_dyn, 10))
            flex_p90 = float(np.percentile(shared_dyn, 90))
            flex_sd = float(np.std(shared_dyn))
            flex_wp = float(np.mean(shared_dyn > opp_slot)) if opp_slot is not None else None
        else:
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
    remaining_pids: Iterable[str] | None = None,
) -> tuple[list[tuple[str, str]], list[str]] | tuple[None, None]:
    """Assign `subset_pids` to distinct legal slots preferring tightest, least-demanded positions first."""
    if not subset_pids:
        return [], list(avail_slots)
    n_s = len(avail_slots)
    n_p = len(subset_pids)
    if n_p > n_s:
        return None, None
    subset_set = set(subset_pids)
    rem_pool = (
        [
            q
            for q in remaining_pids
            if q not in subset_set
            and q in plans
            and plans[q].status != "OUT"
            and float(plans[q].ev_total or 0.0) > 0.0
        ]
        if remaining_pids is not None
        else []
    )
    rem_pos_sets = [{str(x).upper() for x in plans[q].positions} for q in rem_pool]
    cost = np.full((n_s, n_p), 1e6, dtype=float)
    for i, sl in enumerate(avail_slots):
        alw = SLOT_ELIGIBILITY.get(sl, SLOT_ELIGIBILITY["UTIL"])
        scarcity = len(alw)
        # Among equally tight slots (e.g. PF vs C both scarcity=1), close the slot
        # with FEWER remaining eligible unlocked players first (e.g. lock C, keep PF open).
        slot_demand = sum(1 for fpos_q in rem_pos_sets if sl == "UTIL" or bool(fpos_q & alw))
        demand_pen = min(slot_demand, 25) * 0.25
        for j, pid in enumerate(subset_pids):
            p = plans[pid]
            fpos = {str(x).upper() for x in p.positions}
            if sl == "UTIL" or (fpos & alw):
                cost[i, j] = scarcity * 10.0 + demand_pen + len(fpos) * 0.1 - float(p.sleeper_score) * 0.001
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

    avail_after_base, base_locked_sum, base_locked_pids, base_pinned, other_must_start = _resolve_base_lock_state(
        plans,
        active_slots,
        my_res.get("effective_pinned_slots") or {},
        my_res.get("must_start_pids") or [],
        reserve_set,
    )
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

    n_tot = len(my_res["total_draws"])
    m_sims = min(max(1, int(n_screen_sims)), max(1, n_tot))
    idx_sub = np.linspace(0, n_tot - 1, num=m_sims, dtype=int) if n_tot > m_sims else np.arange(n_tot, dtype=int)
    opp_arr = np.asarray(opp_tot, dtype=float) if opp_tot is not None else None
    opp_sub = opp_arr[idx_sub] if (opp_arr is not None and len(opp_arr) >= n_tot) else None
    opp_full = opp_arr if (opp_arr is not None and len(opp_arr) >= n_tot) else None

    screened: list[dict] = []
    for r in range(len(search_open) + 1):
        for sub in itertools.combinations(search_open, r):
            sub_set = set(sub)
            rem_unlocked = [q for q in non_ir_pids if q not in base_pinned and q not in sub_set]
            chosen, rem_slots = _assign_tightest_collision_free_slots(
                list(sub), avail_after_base, plans, remaining_pids=rem_unlocked
            )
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
                    "full_eval": False,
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

    slot_ctx = my_res.get("slot_sharing_ctx")
    cutoff_shift = float(my_res.get("win_cutoff_shift", 0.0))
    m_eval = int(slot_ctx["n_sims"]) if slot_ctx is not None else n_tot
    opp_eval = opp_arr[:m_eval] if (opp_arr is not None and len(opp_arr) >= m_eval) else None

    def _eval_candidate_full(c: dict) -> None:
        if c.get("full_eval"):
            return
        if slot_ctx is not None:
            lock_pids_c = set(base_locked_pids) | {pid for _, pid in c["chosen"]}
            lock_sum_c = base_locked_sum + sum(float(plans[pid].sleeper_score) for _, pid in c["chosen"])
            sh_draws = simulate_optimal_slot_sharing(
                slot_ctx, c["rem_slots"], lock_sum_c, lock_pids_c, idx_sub=None, cutoff_shift=cutoff_shift
            )
            if sh_draws is not None:
                c["wp"] = float(np.mean(sh_draws > opp_eval)) if opp_eval is not None else None
                c["ev"] = float(np.mean(sh_draws))
                c["p10"] = float(np.percentile(sh_draws, 10))
                c["p90"] = float(np.percentile(sh_draws, 90))
                c["sd"] = float(np.std(sh_draws))
                c["full_eval"] = True
                return
        tot_full, _ = _eval_joint_plan_draws(
            c["chosen"],
            c["rem_slots"],
            base_pinned,
            other_must_start,
            non_ir_pids,
            plans,
            open_pass_ev,
            open_pass_draws,
            idx_sub=None,
        )
        c["wp"] = float(np.mean(tot_full > opp_full)) if opp_full is not None else None
        c["ev"] = float(np.mean(tot_full))
        c["p10"] = float(np.percentile(tot_full, 10))
        c["p90"] = float(np.percentile(tot_full, 90))
        c["sd"] = float(np.std(tot_full))
        c["full_eval"] = True

    if slot_ctx is not None:
        # Evaluate top screened contenders (plus all 1-lock options, Pass All, and floor/ceiling extremes) on full canonical m_eval draws
        ranked_idx = sorted(
            range(len(screened)),
            key=lambda i: (screened[i]["wp"] if screened[i]["wp"] is not None else 0.0, screened[i]["ev"]),
            reverse=True,
        )
        top_set: set[int] = set(ranked_idx[:8])
        by_p10 = sorted(range(len(screened)), key=lambda i: (screened[i]["p10"], -screened[i]["sd"]), reverse=True)
        by_p90 = sorted(range(len(screened)), key=lambda i: screened[i]["p90"], reverse=True)
        top_set.update(by_p10[:2])
        top_set.update(by_p90[:2])
        for i, c in enumerate(screened):
            if c["n_locks"] <= 1:
                top_set.add(i)
        for i in top_set:
            _eval_candidate_full(screened[i])
        eval_pool = [screened[i] for i in top_set]
    else:
        for c in screened:
            _eval_candidate_full(c)
        eval_pool = screened

    best_c = max(eval_pool, key=_win_rank_key)
    pass_all_c = next((c for c in screened if c["n_locks"] == 0), screened[0])
    _eval_candidate_full(pass_all_c)
    picked: list[tuple[str, str, str, dict]] = []  # (id, label, tone, candidate)
    used_keys: set[frozenset] = set()

    def _add_pick(plan_id: str, label: str, tone: str, cand: dict | None) -> None:
        if cand is None or cand["key"] in used_keys:
            return
        _eval_candidate_full(cand)
        used_keys.add(cand["key"])
        picked.append((plan_id, label, tone, cand))

    _add_pick("recommended", "🏆 Recommended · Max Win%", "lock", best_c)

    # Next best option with a different number of locks (shows lock N vs N-1 / N+1 tradeoff)
    diff_count_cands = [c for c in eval_pool if c["n_locks"] != best_c["n_locks"] and c["n_locks"] > 0]
    if diff_count_cands:
        next_best_c = max(diff_count_cands, key=_win_rank_key)
        _add_pick("next_best", f"⚖️ Next Best · Lock {next_best_c['n_locks']}", "cyan", next_best_c)

    # Safest floor option within 8% Win% of best (or highest P10 overall)
    best_wp = best_c["wp"] if best_c["wp"] is not None else 0.0
    safe_pool = [
        c for c in eval_pool
        if c["key"] not in used_keys and (c["wp"] is None or c["wp"] >= best_wp - 0.08)
    ] or [c for c in eval_pool if c["key"] not in used_keys]
    if safe_pool:
        safest_c = max(safe_pool, key=lambda c: (round(c["p10"], 1), -round(c["sd"], 1), c["wp"] or 0.0))
        _add_pick("safest", f"🛡️ Safest · Max Floor ({safest_c['n_locks']})", "safe", safest_c)

    # Pure Max Expected Points if distinct
    rem_pool = [c for c in eval_pool if c["key"] not in used_keys]
    if rem_pool:
        ev_c = max(rem_pool, key=lambda c: (round(c["ev"], 2), c["wp"] or 0.0, -c["scarcity_sum"]))
        if ev_c["ev"] >= best_c["ev"] - 0.25:
            _add_pick("max_ev", f"📈 Max EV ({ev_c['n_locks']})", "cyan", ev_c)

    # High-ceiling option within 12% Win% of best
    ceil_pool = [
        c for c in eval_pool
        if c["key"] not in used_keys and (c["wp"] is None or c["wp"] >= best_wp - 0.12)
    ] or [c for c in eval_pool if c["key"] not in used_keys]
    if ceil_pool:
        ceil_c = max(ceil_pool, key=lambda c: (round(c["p90"], 1), c["wp"] or 0.0))
        _add_pick("high_ceiling", f"🚀 High Ceiling ({ceil_c['n_locks']})", "pass", ceil_c)

    # Include Pass All reference baseline if distinct and space remains
    if len(picked) < 5 and pass_all_c["key"] not in used_keys:
        _add_pick("pass_all", "⏭️ Pass All · Wait", "neutral", pass_all_c)

    pass_full_wp = pass_all_c["wp"]
    pass_full_ev = float(pass_all_c["ev"])

    out_plans: list[dict] = []
    rec_slot_by_pid: dict[str, str] = {pid: sl for sl, pid in best_c["chosen"]}
    rec_lock_pids = set(rec_slot_by_pid.keys())

    for plan_id, label, tone, cand in picked:
        wp_full = cand["wp"]
        ev_full = float(cand["ev"])
        p10_full = float(cand["p10"])
        p90_full = float(cand["p90"])
        sd_full = float(cand["sd"])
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
    locked_scores: Mapping[str, float] | None = None,
    opp_locked_scores: Mapping[str, float] | None = None,
    n_sims: int = 40_000,
    seed: int = 2026,
    slot_sims: int = CANONICAL_SLOT_SIMS,
    saved_snapshots: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict:
    """Run correlated matchup simulation + Win%-aware Lock-In decision analysis."""
    # Generate shared game-environment shocks for all games in the week
    game_shock_map = _build_game_shock_map(week_schedule_df, n_sims=n_sims, seed=seed, slot_sims=slot_sims)

    precomputed_preds: dict[str, list[dict]] | None = None
    if opp_team is not None:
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
        hist_dt = pd.to_datetime(history_df["game_date"]).dt.normalize()
        if len(week_schedule_df) > 0:
            hist_wk = history_df[(hist_dt >= week_start.normalize()) & (hist_dt <= week_end.normalize())].copy()
        else:
            hist_wk = history_df[hist_dt >= week_start.normalize()].copy()
        snapshot_wk_games = getattr(snapshot, "week_player_games", None) or {}
        rem_sched, _, _ = _build_remaining_schedule(week_schedule_df, hist_wk, snapshot_wk_games)
        both_pids = list(dict.fromkeys([*my_team.players, *opp_team.players]))
        precomputed_preds = _predict_player_games(both_pids, snapshot, history_df, rem_sched, model)

    my_res = analyze_team_week(
        my_team,
        snapshot,
        history_df,
        week_schedule_df,
        model,
        locked_overrides=locked_overrides,
        locked_slots=locked_slots,
        locked_scores=locked_scores,
        n_sims=n_sims,
        seed=seed,
        game_shock_map=game_shock_map,
        precomputed_preds_by_key=precomputed_preds,
        slot_sims=slot_sims,
    )

    if opp_team is None:
        my_res["slot_sharing_ctx"] = None
        my_res["open_pass_draws"] = {}
        return {
            "my": my_res,
            "opp": None,
            "win_prob": None,
            "win_prob_low": None,
            "win_prob_high": None,
            "margin_mean": None,
            "margin_sd": None,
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
        locked_scores=opp_locked_scores,
        n_sims=n_sims,
        seed=seed,
        game_shock_map=game_shock_map,
        precomputed_preds_by_key=precomputed_preds,
        include_auto_open_locks=False,
        slot_sims=slot_sims,
    )

    my_tot = my_res["total_draws"]
    opp_tot = opp_res["total_draws"]
    my_eval = _canonical_eval_draws(my_res)
    opp_eval = _canonical_eval_draws(opp_res)
    odds = _compute_matchup_odds(my_eval, opp_eval)
    win_prob = float(odds["win_prob"])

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
        p_list = [float(g.get("p_play", _p_play_from_injury(plan.injury_status))) for g in plan.remaining_games]
        b2b_list = [float(g.get("is_b2b", 0.0)) for g in plan.remaining_games]
        rem_draws, V_ev = solve_ev_dp(
            g_triples,
            p_list,
            n_sims=n_sims,
            rng=rng,
            game_shocks=shocks,
            is_b2b_flags=b2b_list,
            early_exit_prob=float(getattr(plan, "early_exit_rate", 0.025) or 0.025),
            injury_status=plan.injury_status,
        )

        cur_score = plan.sleeper_score if plan.status == "PLAYED_OPEN" else None
        ma = solve_matchup_aware_cutoff(cur_score, rem_draws, other_draws, opp_tot)

        plan.win_opt_cutoff = ma["win_opt_cutoff"]
        plan.p_win_lock = ma["p_win_lock"]
        plan.p_win_pass = ma["p_win_pass"]
        plan.win_prob_delta = ma["win_prob_delta"]
        holistic_action: str | None = None
        holistic_slot: str | None = None
        standalone_recommendation = str(ma["recommendation"])
        standalone_best_slot: str | None = None
        standalone_win_prob_delta = ma["win_prob_delta"]
        if plan.status == "PLAYED_OPEN":
            slot_eval = evaluate_lock_slot_options(
                pid,
                my_res,
                snapshot.roster_positions,
                opp_tot=opp_tot,
                baseline_win_prob=win_prob,
            )
            best_lock_slot = slot_eval["best_slot"]
            standalone_best_slot = best_lock_slot
            slot_reason = slot_eval["reason"]
            if my_res.get("slot_sharing_ctx") is not None and best_lock_slot:
                best_opt = next(
                    (o for o in slot_eval["options"] if o.get("available") and o.get("slot") == best_lock_slot),
                    None,
                )
                if best_opt and best_opt.get("flex_win_prob") is not None:
                    plan.p_win_lock = float(best_opt["flex_win_prob"])
                    plan.p_win_pass = float(win_prob)
                    plan.win_prob_delta = plan.p_win_lock - plan.p_win_pass
                    ma["p_win_lock"] = plan.p_win_lock
                    ma["p_win_pass"] = plan.p_win_pass
                    ma["win_prob_delta"] = plan.win_prob_delta
                    standalone_win_prob_delta = plan.win_prob_delta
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
                            None,
                        )
                        if claimer_name:
                            slot_reason = (
                                f"Holistic plan assigns {holistic_slot} "
                                f"({prev_single} allocated to {claimer_name}) to avoid slot collision."
                            )
                        else:
                            slot_reason = (
                                f"Holistic plan assigns {holistic_slot} "
                                f"(keeps {prev_single} open for remaining starters vs standalone {prev_single})."
                            )
                else:
                    holistic_action = "PASS"
                    plan.recommendation = "PASS"
            else:
                plan.recommendation = str(ma["recommendation"])
            if my_res.get("slot_sharing_ctx") is not None and best_lock_slot:
                chosen_opt = next(
                    (o for o in slot_eval["options"] if o.get("available") and o.get("slot") == best_lock_slot),
                    None,
                )
                if chosen_opt and chosen_opt.get("flex_win_prob") is not None:
                    plan.p_win_lock = float(chosen_opt["flex_win_prob"])
                    plan.p_win_pass = float(win_prob)
                    plan.win_prob_delta = plan.p_win_lock - plan.p_win_pass
                    ma["p_win_lock"] = plan.p_win_lock
                    ma["p_win_pass"] = plan.p_win_pass
                    ma["win_prob_delta"] = plan.win_prob_delta
        else:
            slot_eval = None
            best_lock_slot = None
            slot_reason = None

        g0 = plan.remaining_games[0]
        pstat = (my_res.get("open_pass_stats") or {}).get(pid) if plan.status == "PLAYED_OPEN" else None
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
                "prob_beat_current": pstat["prob_beat_current"] if pstat else None,
                "prob_beat_current_pct": pstat["prob_beat_current_pct"] if pstat else None,
                "pass_ev": pstat["pass_ev"] if pstat else None,
                "pass_ev_range": pstat["pass_ev_range"] if pstat else None,
                "recommendation": plan.recommendation,
                "best_lock_slot": best_lock_slot,
                "standalone_recommendation": standalone_recommendation,
                "standalone_best_slot": standalone_best_slot,
                "standalone_win_prob_delta": standalone_win_prob_delta,
                "holistic_action": holistic_action,
                "holistic_slot": holistic_slot,
                "slot_posture": slot_eval["posture"] if slot_eval else None,
                "slot_posture_label": slot_eval["posture_label"] if slot_eval else None,
                "slot_reason": slot_reason,
                "slot_options": slot_eval["options"] if slot_eval else [],
            }
        )

    win_trajectory = compute_weekly_win_trajectory(
        my_res=my_res,
        opp_res=opp_res,
        history_df=history_df,
        week_schedule_df=week_schedule_df,
        scoring=snapshot.scoring_settings,
        team_a_name=my_team.display_name,
        team_b_name=opp_team.display_name,
        saved_snapshots=saved_snapshots,
    )

    my_res["slot_sharing_ctx"] = None
    my_res["open_pass_draws"] = {}
    if opp_res is not None:
        opp_res["slot_sharing_ctx"] = None
        opp_res["open_pass_draws"] = {}

    return {
        "my": my_res,
        "opp": opp_res,
        "win_prob": win_prob,
        "win_prob_low": odds["win_prob_low"],
        "win_prob_high": odds["win_prob_high"],
        "margin_mean": float(my_res["mean"] - opp_res["mean"]),
        "margin_sd": round(float(odds["margin_sd"]), 1),
        "win_trajectory": win_trajectory,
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
    locked_scores_by_roster: Mapping[str | int, Mapping[str, float]] | None = None,
    n_sims: int = 10_000,
    seed: int = 2026,
    slot_sims: int = CANONICAL_SLOT_SIMS,
) -> dict:
    """Simulate every team in the league with shared game shocks and compute all H2H / pairwise odds."""
    game_shock_map = _build_game_shock_map(week_schedule_df, n_sims=n_sims, seed=seed, slot_sims=slot_sims)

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
    hist_dt = pd.to_datetime(history_df["game_date"]).dt.normalize()
    if len(week_schedule_df) > 0:
        hist_wk = history_df[(hist_dt >= week_start.normalize()) & (hist_dt <= week_end.normalize())].copy()
    else:
        hist_wk = history_df[hist_dt >= week_start.normalize()].copy()
    snapshot_wk_games = getattr(snapshot, "week_player_games", None) or {}
    rem_sched, _, _ = _build_remaining_schedule(week_schedule_df, hist_wk, snapshot_wk_games)

    all_pids = list(dict.fromkeys(pid for t in snapshot.teams.values() for pid in t.players))
    preds_by_key = _predict_player_games(all_pids, snapshot, history_df, rem_sched, model)

    locks_map = {str(k): dict(v) for k, v in (locks_by_roster or {}).items()}
    slots_map = {str(k): dict(v) for k, v in (slots_by_roster or {}).items()}
    scores_map = {str(k): dict(v) for k, v in (locked_scores_by_roster or {}).items()}

    team_results: dict[int, dict] = {}
    for rid, team in snapshot.teams.items():
        res = analyze_team_week(
            team=team,
            snapshot=snapshot,
            history_df=history_df,
            week_schedule_df=week_schedule_df,
            model=model,
            locked_overrides=locks_map.get(str(rid)),
            locked_slots=slots_map.get(str(rid)),
            locked_scores=scores_map.get(str(rid)),
            n_sims=n_sims,
            seed=seed,
            game_shock_map=game_shock_map,
            precomputed_preds_by_key=preds_by_key,
            slot_sims=slot_sims,
        )
        res["slot_sharing_ctx"] = None
        res["open_pass_draws"] = {}
        team_results[rid] = res

    rids = sorted(team_results.keys())
    pairwise_win_prob: dict[str, dict[str, float]] = {}
    allplay_win_pct: dict[int, float] = {}
    for rid_a in rids:
        da_raw = _canonical_eval_draws(team_results[rid_a])
        row_probs: dict[str, float] = {}
        wins_sum = 0.0
        opp_cnt = 0
        for rid_b in rids:
            if rid_a == rid_b:
                row_probs[str(rid_b)] = 0.5
            else:
                db_raw = _canonical_eval_draws(team_results[rid_b])
                da, db = _align_eval_pair(da_raw, db_raw)
                wp = float(np.mean(da > db)) if len(da) > 0 else 0.5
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
        odds_m = _compute_matchup_odds(
            _canonical_eval_draws(team_results[rid_a]),
            _canonical_eval_draws(team_results[rid_b]),
        )
        matchups_out.append(
            {
                "matchup_id": mid,
                "team_a_id": rid_a,
                "team_b_id": rid_b,
                "win_prob_a": odds_m["win_prob"],
                "win_prob_low_a": odds_m["win_prob_low"],
                "win_prob_high_a": odds_m["win_prob_high"],
                "margin_mean": round(float(team_results[rid_a]["mean"] - team_results[rid_b]["mean"]), 1),
                "margin_sd": round(float(odds_m["margin_sd"]), 1),
            }
        )

    return {
        "teams": team_results,
        "matchups": matchups_out,
        "pairwise_win_prob": pairwise_win_prob,
        "allplay_win_pct": allplay_win_pct,
    }


def compute_weekly_win_trajectory(
    my_res: dict,
    opp_res: dict,
    history_df: pd.DataFrame,
    week_schedule_df: pd.DataFrame,
    scoring: Mapping[str, float],
    team_a_name: str = "You",
    team_b_name: str = "Opponent",
    saved_snapshots: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict:
    """Build day-by-day Win% trajectory, variability decay, and player impact attribution."""
    from scipy.special import ndtr

    my_tot, opp_tot = _align_eval_pair(
        _canonical_eval_draws(my_res),
        _canonical_eval_draws(opp_res),
    )
    diff_now = my_tot - opp_tot
    wp_now = float(np.mean(diff_now > 0.0))
    sd_now = float(np.std(diff_now))
    margin_now = float(np.mean(diff_now))
    my_mean_now = float(np.mean(my_tot)) if len(my_tot) > 0 else float(my_res.get("mean", 0.0))
    opp_mean_now = float(np.mean(opp_tot)) if len(opp_tot) > 0 else float(opp_res.get("mean", 0.0))

    if len(week_schedule_df) > 0:
        sched_dates = pd.to_datetime(week_schedule_df["game_date"]).dt.normalize()
        week_start = sched_dates.min()
        week_end = sched_dates.max()
    else:
        today_norm = pd.Timestamp.today().normalize()
        week_start = today_norm
        week_end = today_norm

    all_days = [
        d.strftime("%Y-%m-%d")
        for d in pd.date_range(week_start, week_end, freq="D")
    ]

    # Build pre-week player baseline (mean fpts in last 10 games before week_start)
    pre_mu_by_key: dict[str, float] = {}
    past_games_by_key_day: dict[tuple[str, str], float] = {}
    if len(history_df) > 0:
        hdf = history_df.copy()
        hdf["_dt"] = pd.to_datetime(hdf["game_date"]).dt.normalize()
        hdf["_fpts"] = calc_fpts_vec(hdf, scoring=scoring)
        pre_df = hdf[hdf["_dt"] < week_start].sort_values("_dt")
        if len(pre_df) > 0:
            for pk, grp in pre_df.groupby("player_key"):
                pre_mu_by_key[str(pk)] = float(grp["_fpts"].tail(10).mean())
        wk_df = hdf[(hdf["_dt"] >= week_start) & (hdf["_dt"] <= week_end)]
        if len(wk_df) > 0:
            for (pk, dt), grp in wk_df.groupby(["player_key", "_dt"]):
                past_games_by_key_day[(str(pk), dt.strftime("%Y-%m-%d"))] = float(grp["_fpts"].iloc[-1])

    my_plans: dict[str, PlayerWeekPlan] = my_res.get("plans") or {}
    opp_plans: dict[str, PlayerWeekPlan] = opp_res.get("plans") or {}

    def _side_day_events(plans: Mapping[str, PlayerWeekPlan], side_label: str, sign: float):
        # Returns (past_by_day, future_by_day)
        past_by_day: dict[str, list[dict]] = defaultdict(list)
        future_by_day: dict[str, list[dict]] = defaultdict(list)
        for pid, pl in plans.items():
            if pl.status == "OUT":
                continue
            is_locked_player = pl.status in {"LOCKED_USER", "LOCKED_EARLIER", "FINAL"}
            weight = 1.0 if (pl.slot not in {"BN", "IR"} or is_locked_player or pl.status == "PLAYED_OPEN") else 0.35
            base_mu = pre_mu_by_key.get(pl.player_key, float(pl.ev_total or 18.0))

            # Merge authoritative Sleeper played_games with history_df fallback by day
            day_scores: dict[str, float] = {}
            for d_str in all_days:
                act_hist = past_games_by_key_day.get((pl.player_key, d_str))
                if act_hist is not None:
                    day_scores[d_str] = float(act_hist)
            for pg in (pl.played_games or []):
                pg_date = str(pg.get("date") or "")[:10]
                if pg_date and pg.get("fpts") is not None:
                    day_scores[pg_date] = float(pg["fpts"])

            if is_locked_player and day_scores:
                # Locked player only impacts the single game day where they locked
                target_score = float(pl.sleeper_score or 0.0)
                sorted_days = sorted(day_scores.keys())
                matched_day = next(
                    (ds for ds in sorted_days if abs(day_scores[ds] - target_score) <= 0.25),
                    None,
                )
                if matched_day is None:
                    matched_day = min(sorted_days, key=lambda ds: abs(day_scores[ds] - target_score))
                day_scores = {matched_day: float(day_scores[matched_day])}

            # Track high-water mark for unlocked multi-game players to avoid double-counting misses
            best_so_far: float | None = None
            for d_str in sorted(day_scores.keys()):
                act = day_scores[d_str]
                if is_locked_player or best_so_far is None:
                    delta_pts = (act - base_mu) * weight
                    best_so_far = act
                elif act > best_so_far:
                    delta_pts = (act - best_so_far) * weight
                    best_so_far = act
                else:
                    delta_pts = -0.15 * max(0.0, base_mu - act) * weight
                wp_without = float(np.mean((diff_now - sign * delta_pts) > 0.0))
                wp_contrib = (wp_now - wp_without) * 100.0
                past_by_day[d_str].append(
                    {
                        "player_id": pid,
                        "player_name": pl.player_name,
                        "side": side_label,
                        "sign": sign,
                        "actual": round(act, 1),
                        "baseline": round(base_mu, 1),
                        "pts_delta": round(delta_pts, 1),
                        "win_pct_delta": round(wp_contrib, 2),
                        "status": pl.status,
                        "locked": bool(is_locked_player),
                        "is_past": True,
                    }
                )

            if is_locked_player or pl.status == "WEEK_DONE":
                continue

            for g in pl.remaining_games:
                d_str = str(g.get("date") or "")
                if not d_str:
                    continue
                g_sd = float(0.5 * (g.get("down_sd", g.get("sd", 6.5)) + g.get("up_sd", g.get("sd", 6.5))))
                g_mu = float(g.get("mu", 18.0))
                p_play = float(g.get("p_play", _p_play_from_injury(pl.injury_status)))
                eff_sd = g_sd * sqrt(p_play) * (1.0 if pl.slot not in {"BN", "IR"} else 0.45)
                wp_up = float(np.mean((diff_now + sign * eff_sd) > 0.0))
                wp_dn = float(np.mean((diff_now - sign * eff_sd) > 0.0))
                swing_pct = abs(wp_up - wp_dn) * 50.0
                future_by_day[d_str].append(
                    {
                        "player_id": pid,
                        "player_name": pl.player_name,
                        "side": side_label,
                        "sign": sign,
                        "proj": round(g_mu, 1),
                        "sd": round(eff_sd, 1),
                        "var": eff_sd * eff_sd,
                        "win_pct_swing": round(swing_pct, 2),
                        "label": g.get("label", d_str),
                        "locked": False,
                        "is_past": False,
                    }
                )
        return past_by_day, future_by_day

    my_past, my_fut = _side_day_events(my_plans, team_a_name, +1.0)
    opp_past, opp_fut = _side_day_events(opp_plans, team_b_name, -1.0)

    past_days = sorted(set(my_past.keys()) | set(opp_past.keys()))
    fut_days = sorted(set(my_fut.keys()) | set(opp_fut.keys()))

    points: list[dict] = []

    # 1. Reconstruct past days backward from Now -> Start using variance-consistent normal CDF
    cum_past_pts = 0.0
    cum_my_pts = 0.0
    cum_opp_pts = 0.0
    cum_past_var = 0.0
    past_points_rev: list[dict] = []
    for d_str in reversed(past_days):
        events = my_past.get(d_str, []) + opp_past.get(d_str, [])
        day_pts_a = sum(float(e["pts_delta"]) for e in my_past.get(d_str, []))
        day_pts_b = sum(float(e["pts_delta"]) for e in opp_past.get(d_str, []))
        day_pts = day_pts_a - day_pts_b
        proj_a_after = my_mean_now - cum_my_pts
        proj_b_after = opp_mean_now - cum_opp_pts
        # Approximate variance resolved on that day (~7.0^2 per starter game)
        day_var = sum((7.0 if abs(e["pts_delta"]) > 0 else 5.0) ** 2 for e in events[:12]) * 0.55
        sd_after = float(sqrt(sd_now * sd_now + cum_past_var))
        sd_before = float(sqrt(sd_now * sd_now + cum_past_var + day_var))
        margin_after = margin_now - cum_past_pts
        margin_before = margin_now - cum_past_pts - day_pts

        if cum_past_var <= 1e-6:
            wp_after = float(np.mean((diff_now - cum_past_pts) > 0.0))
        else:
            wp_after = float(ndtr(margin_after / max(sd_after, 0.5)))
        wp_before = float(ndtr(margin_before / max(sd_before, 0.5)))

        # Scale per-event win_pct_delta against reconstructed sd_after to avoid late-week inflation
        if cum_past_var > 1e-6:
            wp_ref = float(ndtr(margin_after / max(sd_after, 0.5)))
            for e in events:
                sign_e = float(e.get("sign", 1.0))
                wp_no_e = float(ndtr((margin_after - sign_e * float(e["pts_delta"])) / max(sd_after, 0.5)))
                e["win_pct_delta"] = round((wp_ref - wp_no_e) * 100.0, 2)

        events.sort(key=lambda e: abs(e["win_pct_delta"]), reverse=True)
        cum_past_pts += day_pts
        cum_my_pts += day_pts_a
        cum_opp_pts += day_pts_b
        cum_past_var += day_var
        day_dt = pd.Timestamp(d_str)
        rest_past = events[4:] if len(events) > 4 else []
        other_past = (
            {
                "count": len(rest_past),
                "names": [str(e["player_name"]) for e in rest_past],
                "win_pct_delta": round(sum(float(e["win_pct_delta"]) for e in rest_past), 1),
            }
            if rest_past
            else None
        )
        past_points_rev.append(
            {
                "key": d_str,
                "label": day_dt.strftime("%a %m/%d"),
                "phase": "past",
                "win_prob": round(wp_after, 4),
                "win_prob_p10": round(wp_after, 4),
                "win_prob_p25": round(wp_after, 4),
                "win_prob_p75": round(wp_after, 4),
                "win_prob_p90": round(wp_after, 4),
                "day_delta_pct": round((wp_after - wp_before) * 100.0, 1),
                "remaining_sd": round(sd_after, 1),
                "proj_a": round(proj_a_after, 1),
                "proj_b": round(proj_b_after, 1),
                "proj_margin": round(proj_a_after - proj_b_after, 1),
                "day_pts_a": round(day_pts_a, 1),
                "day_pts_b": round(day_pts_b, 1),
                "contributors": events[:8],
                "all_contributors_count": len(events),
                "other_players": other_past,
                "highlight": events[0] if events and abs(events[0]["win_pct_delta"]) >= 1.5 else None,
                "is_snapshot": False,
                "snapshot_kind": "estimated",
            }
        )

    sd_start = float(sqrt(sd_now * sd_now + cum_past_var))
    wp_start = float(ndtr((margin_now - cum_past_pts) / max(sd_start, 0.5))) if cum_past_var > 1e-6 else wp_now
    proj_start_a = my_mean_now - cum_my_pts
    proj_start_b = opp_mean_now - cum_opp_pts
    points.append(
        {
            "key": "start",
            "label": "Start",
            "phase": "start",
            "win_prob": round(wp_start, 4),
            "win_prob_p10": round(wp_start, 4),
            "win_prob_p25": round(wp_start, 4),
            "win_prob_p75": round(wp_start, 4),
            "win_prob_p90": round(wp_start, 4),
            "day_delta_pct": 0.0,
            "remaining_sd": round(sd_start, 1),
            "proj_a": round(proj_start_a, 1),
            "proj_b": round(proj_start_b, 1),
            "proj_margin": round(proj_start_a - proj_start_b, 1),
            "day_pts_a": 0.0,
            "day_pts_b": 0.0,
            "contributors": [],
            "highlight": None,
            "is_snapshot": False,
            "snapshot_kind": "estimated",
        }
    )
    points.extend(reversed(past_points_rev))

    # 2. Now anchor (if no past days, Start == Now)
    if past_days:
        points.append(
            {
                "key": "now",
                "label": "Now",
                "phase": "now",
                "win_prob": round(wp_now, 4),
                "win_prob_p10": round(wp_now, 4),
                "win_prob_p25": round(wp_now, 4),
                "win_prob_p75": round(wp_now, 4),
                "win_prob_p90": round(wp_now, 4),
                "day_delta_pct": 0.0,
                "remaining_sd": round(sd_now, 1),
                "proj_a": round(my_mean_now, 1),
                "proj_b": round(opp_mean_now, 1),
                "proj_margin": round(margin_now, 1),
                "day_pts_a": 0.0,
                "day_pts_b": 0.0,
                "contributors": [],
                "highlight": None,
                "is_snapshot": False,
                "snapshot_kind": "live",
            }
        )

    # 3. Future days forward from Now -> Week End (variability decays to 0.0)
    fut_var_by_day = {
        d_str: sum(e["var"] for e in (my_fut.get(d_str, []) + opp_fut.get(d_str, [])))
        for d_str in fut_days
    }
    tot_fut_var = sum(fut_var_by_day.values())
    cum_resolved_var = 0.0
    rng_fan = np.random.default_rng(202699)
    z_fan = rng_fan.standard_normal(800)

    for idx_f, d_str in enumerate(fut_days):
        events = my_fut.get(d_str, []) + opp_fut.get(d_str, [])
        events.sort(key=lambda e: e["win_pct_swing"], reverse=True)
        cum_resolved_var += fut_var_by_day[d_str]
        if idx_f == len(fut_days) - 1 or tot_fut_var <= 1e-6:
            rem_frac = 0.0
        else:
            rem_frac = max(0.0, 1.0 - cum_resolved_var / tot_fut_var)
        # Remaining variability shrinks as games complete and slots lock
        rem_sd = float(sd_now * sqrt(rem_frac))
        resolved_sd = float(sqrt(max(0.0, sd_now * sd_now - rem_sd * rem_sd)))

        if rem_sd < 0.4:
            # Final day resolves to 0 or 1 across realizations; expected Win% = wp_now
            end_wps = np.where((margin_now + resolved_sd * z_fan) > 0.0, 1.0, 0.0)
            wp_med = wp_now
            p10, p25, p75, p90 = 0.0 if wp_now < 0.90 else 1.0, float(np.percentile(end_wps, 25)), float(np.percentile(end_wps, 75)), 1.0 if wp_now > 0.10 else 0.0
        else:
            # Normal approximation for conditional Win% at end of day d_str
            # Phi((margin_now + resolved_sd * z) / rem_sd)
            cond_wps = ndtr((margin_now + resolved_sd * z_fan) / rem_sd)
            wp_med = float(np.mean(cond_wps))
            p10 = float(np.percentile(cond_wps, 10))
            p25 = float(np.percentile(cond_wps, 25))
            p75 = float(np.percentile(cond_wps, 75))
            p90 = float(np.percentile(cond_wps, 90))

        day_dt = pd.Timestamp(d_str)
        rest_fut = events[4:] if len(events) > 4 else []
        other_fut = (
            {
                "count": len(rest_fut),
                "names": [str(e["player_name"]) for e in rest_fut],
                "win_pct_swing": round(sqrt(sum(float(e["win_pct_swing"]) ** 2 for e in rest_fut)), 1),
            }
            if rest_fut
            else None
        )
        points.append(
            {
                "key": d_str,
                "label": day_dt.strftime("%a %m/%d"),
                "phase": "future",
                "win_prob": round(wp_med, 4),
                "win_prob_p10": round(p10, 4),
                "win_prob_p25": round(p25, 4),
                "win_prob_p75": round(p75, 4),
                "win_prob_p90": round(p90, 4),
                "day_delta_pct": 0.0,
                "remaining_sd": round(rem_sd, 1),
                "proj_a": round(my_mean_now, 1),
                "proj_b": round(opp_mean_now, 1),
                "proj_margin": round(margin_now, 1),
                "day_pts_a": 0.0,
                "day_pts_b": 0.0,
                "contributors": events[:8],
                "all_contributors_count": len(events),
                "other_players": other_fut,
                "highlight": events[0] if events and events[0]["win_pct_swing"] >= 2.5 else None,
                "is_snapshot": False,
                "snapshot_kind": "projected",
            }
        )

    # 4. Overlay immutable frozen snapshots for Start and completed past days
    if saved_snapshots:
        for pt in points:
            if pt.get("phase") not in {"start", "past"}:
                continue
            snap_pt = saved_snapshots.get(str(pt.get("key") or ""))
            if not isinstance(snap_pt, Mapping) or snap_pt.get("win_prob") is None:
                continue
            wp_s = round(float(snap_pt["win_prob"]), 4)
            pt["win_prob"] = wp_s
            pt["win_prob_p10"] = wp_s
            pt["win_prob_p25"] = wp_s
            pt["win_prob_p75"] = wp_s
            pt["win_prob_p90"] = wp_s
            for field in ("remaining_sd", "proj_a", "proj_b", "proj_margin"):
                if snap_pt.get(field) is not None:
                    pt[field] = round(float(snap_pt[field]), 1)
            if snap_pt.get("contributors"):
                pt["contributors"] = list(snap_pt["contributors"])
                pt["all_contributors_count"] = int(snap_pt.get("all_contributors_count", len(pt["contributors"])))
                pt["other_players"] = snap_pt.get("other_players")
                pt["highlight"] = snap_pt.get("highlight")
                if snap_pt.get("day_pts_a") is not None:
                    pt["day_pts_a"] = round(float(snap_pt["day_pts_a"]), 1)
                if snap_pt.get("day_pts_b") is not None:
                    pt["day_pts_b"] = round(float(snap_pt["day_pts_b"]), 1)
            pt["is_snapshot"] = True
            pt["snapshot_kind"] = str(snap_pt.get("snapshot_kind") or "eod_frozen")
            if snap_pt.get("recorded_at_utc"):
                pt["recorded_at_utc"] = snap_pt["recorded_at_utc"]

        # Recompute consecutive day_delta_pct so displayed daily swings match plotted Win% values
        prev_wp: float | None = None
        for pt in points:
            phase = pt.get("phase")
            if phase == "start":
                pt["day_delta_pct"] = 0.0
                prev_wp = float(pt["win_prob"])
            elif phase in {"past", "now"}:
                cur_wp = float(pt["win_prob"])
                if prev_wp is not None:
                    pt["day_delta_pct"] = round((cur_wp - prev_wp) * 100.0, 1)
                prev_wp = cur_wp

    snapshot_days = sum(1 for p in points if p.get("is_snapshot"))
    return {
        "team_a": team_a_name,
        "team_b": team_b_name,
        "current_win_prob": round(wp_now, 4),
        "current_sd": round(sd_now, 1),
        "current_proj_a": round(my_mean_now, 1),
        "current_proj_b": round(opp_mean_now, 1),
        "snapshot_days": snapshot_days,
        "points": points,
    }

