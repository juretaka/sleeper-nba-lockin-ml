"""Lock-In Dynamic Programming, Matchup-Aware Cutoffs, and Bipartite Lineup Optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
from sleeper_lockin.features import V5_FEATURES, build_live_player_features
from sleeper_lockin.model import LockInHybridModel
from sleeper_lockin.utils import normalize_name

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


def simulate_gamma_draws(
    mu: float, sd: float, n_sims: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample positive skewed fantasy score outcomes from a Gamma distribution."""
    mu_safe = max(1.0, float(mu))
    cv = float(np.clip(float(sd) / max(2.0, mu_safe), 0.14, 0.80))
    shape = 1.0 / (cv**2)
    scale = mu_safe * (cv**2)
    return rng.gamma(shape, scale, size=n_sims)


def solve_ev_dp(
    game_preds: list[tuple[float, float]],
    p_plays: list[float] | None = None,
    bench_mu: float | None = None,
    sat_finish: bool = False,
    n_sims: int = 40_000,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve EV-optimal Lock-In backward induction DP over remaining games."""
    n_g = len(game_preds)
    if n_g == 0:
        return np.zeros(n_sims, dtype=float), np.array([0.0], dtype=float)

    gen = rng or np.random.default_rng(2026)
    probs = p_plays if p_plays is not None else [0.96] * n_g
    draws = [
        np.where(
            gen.random(n_sims) < probs[i],
            simulate_gamma_draws(game_preds[i][0], game_preds[i][1], n_sims, gen),
            0.0,
        )
        for i in range(n_g)
    ]

    V = np.zeros(n_g, dtype=float)
    if sat_finish and bench_mu is not None:
        V[-1] = float(np.mean(np.maximum(draws[-1], bench_mu)))
    elif bench_mu is not None:
        bench_d = simulate_gamma_draws(bench_mu, 6.0, n_sims, gen)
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
    if sat_finish and bench_mu is not None:
        bench_d = simulate_gamma_draws(bench_mu, 6.0, n_sims, gen)
        take_sat = rem & (draws[-1] >= bench_mu)
        out[take_sat] = draws[-1][take_sat]
        out[out < 0] = bench_d[out < 0]
    elif bench_mu is not None:
        bench_d = simulate_gamma_draws(bench_mu, 6.0, n_sims, gen)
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

    # P(s + diff > 0) >= P(win | Pass)  <=>  s >= quantile(-diff, p_win_pass)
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


def optimize_lineup(
    player_evs: Mapping[str, float],
    roster_positions: Iterable[str],
    player_positions: Mapping[str, tuple[str, ...]],
) -> tuple[list[tuple[str, str]], list[str]]:
    """Assign players to legal starting slots maximizing total EV via Hungarian algorithm."""
    active_slots = [s for s in roster_positions if s not in {"BN", "IR", "TAXI"}]
    pids = list(player_evs.keys())
    if not active_slots or not pids:
        return [], pids

    n_slots = len(active_slots)
    n_players = len(pids)
    # Build (n_slots + n_dummy) x n_players or padded square cost matrix
    inelig_penalty = 1e6
    cost = np.full((n_slots, n_players), inelig_penalty, dtype=float)
    for i, slot in enumerate(active_slots):
        allowed = SLOT_ELIGIBILITY.get(slot, SLOT_ELIGIBILITY["UTIL"])
        for j, pid in enumerate(pids):
            fpos = set(player_positions.get(pid, ("UTIL",)))
            if slot == "UTIL" or (fpos & allowed):
                cost[i, j] = -float(player_evs[pid])

    row_ind, col_ind = linear_sum_assignment(cost)
    assignments: list[tuple[str, str]] = []
    used_pids: set[str] = set()
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < inelig_penalty / 2:
            assignments.append((active_slots[r], pids[c]))
            used_pids.add(pids[c])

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
    status: str  # FINAL, LOCKED_EARLIER, PLAYED_OPEN, UPCOMING, OUT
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


def analyze_team_week(
    team: TeamState,
    snapshot: LeagueSnapshot,
    history_df: pd.DataFrame,
    week_schedule_df: pd.DataFrame,
    model: LockInHybridModel,
    locked_overrides: Mapping[str, bool] | None = None,
    n_sims: int = 40_000,
    seed: int = 2026,
) -> dict:
    """Project all rostered players for a team and build optimal legal lineup + draws."""
    rng = np.random.default_rng(seed + team.roster_id)
    overrides = locked_overrides or {}

    # Map player_key -> played fpts in current week from history_df
    week_start = pd.to_datetime(week_schedule_df["game_date"]).min() if len(week_schedule_df) else pd.Timestamp.today()
    hist_wk = history_df[pd.to_datetime(history_df["game_date"]) >= week_start].copy()
    played_by_key: dict[str, list[float]] = {}
    if len(hist_wk) > 0:
        from sleeper_lockin.utils import calc_fpts_vec
        hist_wk["fpts"] = calc_fpts_vec(hist_wk, scoring=snapshot.scoring_settings)
        for pk, grp in hist_wk.sort_values("game_date").groupby("player_key"):
            played_by_key[pk] = [float(x) for x in grp["fpts"].tolist()]

    # Remaining uncompleted games in the week
    rem_sched = week_schedule_df[~week_schedule_df["completed"]].copy()

    player_team_map: dict[str, str] = {}
    info_by_key: dict[str, PlayerInfo] = {}
    for pid in team.players:
        info = snapshot.players_db.get(pid)
        if info:
            player_team_map[info.player_key] = info.team
            info_by_key[info.player_key] = info

    feat_df = build_live_player_features(
        history_df=history_df,
        upcoming_games_df=rem_sched,
        player_team_map=player_team_map,
        injured_out_keys_by_team=snapshot.injured_out_keys_by_team,
        scoring=snapshot.scoring_settings,
    )

    preds_by_key: dict[str, list[dict]] = {}
    if len(feat_df) > 0:
        preds = model.predict(feat_df[V5_FEATURES].to_numpy(dtype=float))
        feat_df = feat_df.copy()
        feat_df["pred_mu"] = preds["mu"]
        feat_df["pred_q16"] = preds["q16"]
        feat_df["pred_q84"] = preds["q84"]
        feat_df["pred_sd"] = preds["sd"]
        for pk, grp in feat_df.sort_values("game_date").groupby("player_key"):
            preds_by_key[pk] = [
                {
                    "date": str(r.game_date.date()),
                    "label": f"{r.game_date.strftime('%m/%d')} {'vs' if r.home else '@'} {r.opponent}"
                    + (" [Cup]" if r.is_nba_cup else ""),
                    "mu": float(r.pred_mu),
                    "q16": float(r.pred_q16),
                    "q84": float(r.pred_q84),
                    "sd": float(r.pred_sd),
                    "vac": float(r.teammate_fpts_vacuum),
                    "defm": float(r.opp_def_mult),
                }
                for r in grp.itertuples(index=False)
            ]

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

        # Determine Lock-In state
        user_locked = overrides.get(pid)
        if user_locked is True:
            status = "LOCKED_USER"
        elif user_locked is False and len(rem_games) > 0:
            status = "PLAYED_OPEN" if sleeper_pts > 0 or played_scores else "UPCOMING"
        elif len(rem_games) == 0:
            status = "FINAL"
        elif len(played_scores) >= 2 and sleeper_pts > 0:
            matches_last = abs(sleeper_pts - played_scores[-1]) <= 0.25
            matches_earlier = any(abs(sleeper_pts - s) <= 0.25 for s in played_scores[:-1])
            status = "LOCKED_EARLIER" if (matches_earlier and not matches_last) else "PLAYED_OPEN"
        elif sleeper_pts > 0 or len(played_scores) >= 1:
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
            draws = np.full(n_sims, sleeper_pts, dtype=float)
            ev_total = sleeper_pts
            ev_cutoff_next = None
            rec = "OUT"
        else:
            g_pairs = [(g["mu"], g["sd"]) for g in rem_games]
            p_list = [p_play_val] * len(g_pairs)
            rem_draws, V = solve_ev_dp(g_pairs, p_list, n_sims=n_sims, rng=rng)
            ev_rem = float(V[0])
            if status == "PLAYED_OPEN":
                # Optimal choice between locking current sleeper_pts vs playing remaining games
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
        )

    # Optimal legal starting lineup (or respect already-locked starter scores if needed)
    assignments, bench_ids = optimize_lineup(player_evs, snapshot.roster_positions, player_pos)
    starter_ids = [pid for _, pid in assignments]
    for slot_name, pid in assignments:
        plans[pid].slot = slot_name

    # Compute total team draws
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
    n_sims: int = 40_000,
    seed: int = 2026,
) -> dict:
    """Run full matchup simulation + Win%-aware Lock-In decision analysis."""
    my_res = analyze_team_week(
        my_team,
        snapshot,
        history_df,
        week_schedule_df,
        model,
        locked_overrides=locked_overrides,
        n_sims=n_sims,
        seed=seed,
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
        n_sims=n_sims,
        seed=seed + 100,
    )

    my_tot = my_res["total_draws"]
    opp_tot = opp_res["total_draws"]
    win_prob = float(np.mean(my_tot > opp_tot))

    # Score-aware / Win%-optimal cutoff for every starter with remaining games
    decisions: list[dict] = []
    rng = np.random.default_rng(seed + 999)
    for slot_name, pid in my_res["assignments"]:
        plan: PlayerWeekPlan = my_res["plans"][pid]
        if plan.status not in {"PLAYED_OPEN", "UPCOMING"} or not plan.remaining_games:
            continue

        other_draws = my_tot - plan.draws
        # For PLAYED_OPEN, simulate passing to remaining games explicitly
        g_pairs = [(g["mu"], g["sd"]) for g in plan.remaining_games]
        p_list = [_p_play_from_injury(plan.injury_status)] * len(g_pairs)
        rem_draws, V_ev = solve_ev_dp(g_pairs, p_list, n_sims=n_sims, rng=rng)

        cur_score = plan.sleeper_score if plan.status == "PLAYED_OPEN" else None
        ma = solve_matchup_aware_cutoff(cur_score, rem_draws, other_draws, opp_tot)

        plan.win_opt_cutoff = ma["win_opt_cutoff"]
        plan.p_win_lock = ma["p_win_lock"]
        plan.p_win_pass = ma["p_win_pass"]
        plan.win_prob_delta = ma["win_prob_delta"]
        if plan.status == "PLAYED_OPEN":
            plan.recommendation = str(ma["recommendation"])

        decisions.append(
            {
                "player_id": pid,
                "player_name": plan.player_name,
                "team": plan.team,
                "slot": slot_name,
                "status": plan.status,
                "current_score": cur_score,
                "next_game": plan.remaining_games[0]["label"],
                "next_pred": plan.remaining_games[0]["mu"],
                "next_q16": plan.remaining_games[0]["q16"],
                "next_q84": plan.remaining_games[0]["q84"],
                "rem_games": len(plan.remaining_games),
                "ev_cutoff": float(V_ev[0]) if plan.status == "PLAYED_OPEN" else (float(V_ev[1]) if len(V_ev) > 1 else float(V_ev[0])),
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
