"""League Power Rankings and Rest-of-Season + 6-Team Playoff Bracket Simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sleeper_lockin.data.sleeper import LeagueSnapshot, SleeperClient
from sleeper_lockin.engine.lockin_dp import optimize_lineup


def simulate_league_season(
    snapshot: LeagueSnapshot,
    ros_df: pd.DataFrame,
    client: SleeperClient | None = None,
    n_sims: int = 10_000,
    seed: int = 2026,
    use_healthy_only: bool = False,
) -> pd.DataFrame:
    """Simulate remaining regular-season weeks and playoffs under Healthy or Injury-Adjusted EVs."""
    val_map = ros_df.set_index("player_id").to_dict(orient="index")
    ev_col = "healthy_weekly_ev" if (use_healthy_only and "healthy_weekly_ev" in ros_df.columns) else "weekly_lockin_ev"
    po_col = "playoff_healthy_ev" if (use_healthy_only and "playoff_healthy_ev" in ros_df.columns) else "playoff_weekly_ev"
    team_ids = sorted(snapshot.teams.keys())
    n_teams = len(team_ids)
    tid_to_idx = {tid: i for i, tid in enumerate(team_ids)}

    # Compute true optimal legal lineup Weekly EV, Playoff EV, and SD for each team
    team_meta: list[dict] = []
    for tid in team_ids:
        t = snapshot.teams[tid]
        evs: dict[str, float] = {}
        po_evs: dict[str, float] = {}
        sds: dict[str, float] = {}
        pos: dict[str, tuple[str, ...]] = {}
        for pid in t.players:
            if pid in t.reserve:
                continue
            info = snapshot.players_db.get(pid)
            if not info:
                continue
            row = val_map.get(pid)
            evs[pid] = float(row[ev_col]) if row else 15.0
            po_evs[pid] = float(row[po_col]) if row else 15.0
            sds[pid] = float(row["weekly_lockin_sd"]) if row else 5.5
            pos[pid] = info.fantasy_positions

        assign, _ = optimize_lineup(evs, snapshot.roster_positions, pos)
        start_pids = [p for _, p in assign]
        wk_ev = float(sum(evs[p] for p in start_pids))
        po_ev = float(sum(po_evs[p] for p in start_pids))
        wk_sd = float(np.sqrt(sum(sds[p] ** 2 for p in start_pids))) if start_pids else 20.0
        team_meta.append(
            {
                "roster_id": tid,
                "team": t.display_name,
                "wins": t.wins,
                "losses": t.losses,
                "ties": t.ties,
                "fpts_for": t.fpts,
                "weekly_ev": wk_ev,
                "playoff_ev": po_ev,
                "weekly_sd": max(15.0, wk_sd),
            }
        )

    mu_vec = np.array([m["weekly_ev"] for m in team_meta], dtype=float)
    po_mu_vec = np.array([m["playoff_ev"] for m in team_meta], dtype=float)
    sd_vec = np.array([m["weekly_sd"] for m in team_meta], dtype=float)
    base_wins = np.array([m["wins"] + 0.5 * m["ties"] for m in team_meta], dtype=float)
    base_fpts = np.array([m["fpts_for"] for m in team_meta], dtype=float)

    # Collect remaining regular-season schedules from Sleeper if available
    reg_weeks = list(range(snapshot.week, snapshot.playoff_week_start))
    week_pairs: list[list[tuple[int, int]]] = []
    if client is not None:
        for wk in reg_weeks:
            try:
                ms = client.get_matchups(snapshot.league_id, wk)
                by_mid: dict[int, list[int]] = {}
                for m in ms:
                    if m.get("matchup_id") is not None and m.get("roster_id") in tid_to_idx:
                        by_mid.setdefault(int(m["matchup_id"]), []).append(
                            tid_to_idx[int(m["roster_id"])]
                        )
                pairs = [(v[0], v[1]) for v in by_mid.values() if len(v) == 2]
                if len(pairs) == n_teams // 2:
                    week_pairs.append(pairs)
                    continue
            except Exception:
                pass
            # Fallback random round-robin pairing
            perm = list(range(n_teams))
            week_pairs.append([(perm[2 * k], perm[2 * k + 1]) for k in range(n_teams // 2)])
    else:
        for wk_idx in range(len(reg_weeks)):
            perm = np.roll(np.arange(n_teams), wk_idx)
            week_pairs.append([(int(perm[2 * k]), int(perm[2 * k + 1])) for k in range(n_teams // 2)])

    rng = np.random.default_rng(seed)
    sim_wins = np.broadcast_to(base_wins, (n_sims, n_teams)).copy()
    sim_fpts = np.broadcast_to(base_fpts, (n_sims, n_teams)).copy()

    for pairs in week_pairs:
        scores = rng.normal(mu_vec, sd_vec, size=(n_sims, n_teams))
        sim_fpts += scores
        for i, j in pairs:
            win_i = scores[:, i] > scores[:, j]
            sim_wins[:, i] += win_i.astype(float)
            sim_wins[:, j] += (~win_i).astype(float)

    # Seed teams per simulation by (wins, total fpts)
    composite = sim_wins * 1e5 + sim_fpts
    order = np.argsort(-composite, axis=1)  # (n_sims, n_teams), rank 0 is #1 seed

    n_po = min(snapshot.playoff_teams, n_teams)
    playoff_counts = np.zeros(n_teams, dtype=float)
    bye_counts = np.zeros(n_teams, dtype=float)
    champ_counts = np.zeros(n_teams, dtype=float)

    has_bye = n_po == 6 and n_teams >= 6
    for s in range(n_sims):
        seeds = order[s, :n_po]
        playoff_counts[seeds] += 1.0
        if has_bye:
            bye_counts[seeds[:2]] += 1.0
            # QF: 3v6, 4v5
            s_qf = rng.normal(po_mu_vec, sd_vec)
            w_36 = seeds[2] if s_qf[seeds[2]] >= s_qf[seeds[5]] else seeds[5]
            w_45 = seeds[3] if s_qf[seeds[3]] >= s_qf[seeds[4]] else seeds[4]
            # SF: 1 vs w_45, 2 vs w_36
            s_sf = rng.normal(po_mu_vec, sd_vec)
            f1 = seeds[0] if s_sf[seeds[0]] >= s_sf[w_45] else w_45
            f2 = seeds[1] if s_sf[seeds[1]] >= s_sf[w_36] else w_36
            # Final
            s_fin = rng.normal(po_mu_vec, sd_vec)
            champ = f1 if s_fin[f1] >= s_fin[f2] else f2
            champ_counts[champ] += 1.0
        else:
            # 4-team bracket
            s_sf = rng.normal(po_mu_vec, sd_vec)
            f1 = seeds[0] if s_sf[seeds[0]] >= s_sf[seeds[3]] else seeds[3]
            f2 = seeds[1] if s_sf[seeds[1]] >= s_sf[seeds[2]] else seeds[2]
            s_fin = rng.normal(po_mu_vec, sd_vec)
            champ = f1 if s_fin[f1] >= s_fin[f2] else f2
            champ_counts[champ] += 1.0

    rows: list[dict] = []
    for idx, m in enumerate(team_meta):
        rows.append(
            {
                "roster_id": m["roster_id"],
                "team": m["team"],
                "record": f"{m['wins']}-{m['losses']}" + (f"-{m['ties']}" if m["ties"] else ""),
                "fpts_for": round(m["fpts_for"], 1),
                "true_weekly_ev": round(m["weekly_ev"], 1),
                "playoff_weekly_ev": round(m["playoff_ev"], 1),
                "proj_wins": round(float(np.mean(sim_wins[:, idx])), 2),
                "playoff_pct": round(100.0 * playoff_counts[idx] / n_sims, 1),
                "bye_pct": round(100.0 * bye_counts[idx] / n_sims, 1),
                "champ_pct": round(100.0 * champ_counts[idx] / n_sims, 1),
            }
        )

    df = pd.DataFrame(rows).sort_values(
        ["champ_pct", "playoff_pct", "true_weekly_ev"], ascending=[False, False, False]
    ).reset_index(drop=True)
    df.insert(0, "power_rank", range(1, len(df) + 1))
    return df
