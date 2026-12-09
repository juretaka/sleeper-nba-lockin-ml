"""
v4 NBA Cup-Aware Anchor-Residual Hybrid + 60,000-Trial Matchup Simulator (Week 8)
=================================================================================
Trains v4 Ridge+GBDT+Conformal model on 26,648 2025-26 games, pulls live 2026-27
Sleeper Weeks 1-7 stats, live ESPN team defense/pace, and live Week 8 Thu-Sun
schedule (including Fri 12/11 SA vs BOS NBA Cup Championship), then computes:
  1. Per-game v4 predictions & bench-adjusted DP Lock-In cutoffs for Team jiraka
  2. Full v4 projections for gpillai24
  3. 60,000-trial Monte Carlo win probability & Castle Lock vs Pass comparison
"""

import json
import urllib.request
import numpy as np
import pandas as pd
import sys

sys.path.append("/working_dir/c_d9520ba33615a140/artifacts/file_generation/ttl=63d/output")
from predict_week6_v4_cup import train_and_evaluate_v4, make_row

UA = {"User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"}

def get_json(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())

def calc_fpts(s):
    pts = float(s.get("pts", 0) or 0)
    reb = float(s.get("reb", 0) or 0)
    ast = float(s.get("ast", 0) or 0)
    stl = float(s.get("stl", 0) or 0)
    blk = float(s.get("blk", 0) or 0)
    to = float(s.get("to", 0) or 0)
    tpm = float(s.get("tpm", 0) or 0)
    dd = float(s.get("dd", 0) or 0)
    td = float(s.get("td", 0) or 0)
    bonus = (2.0 if pts >= 40 else 0.0) + (2.0 if pts >= 50 else 0.0)
    return 0.5 * pts + reb + ast + 2.0 * stl + 2.0 * blk - to + 0.5 * tpm + dd + 2.0 * td + bonus

# Normalize ESPN vs Sleeper team abbreviations
TEAM_MAP = {"SAS": "SA", "NYK": "NY", "GSW": "GS", "NOP": "NO", "WAS": "WSH", "UTA": "UTAH", "PHX": "PHX"}
def norm_team(t):
    return TEAM_MAP.get(t, t)

def fetch_live_defense():
    st = get_json("https://site.api.espn.com/apis/v2/sports/basketball/nba/standings")
    team_ppg, team_oppg = {}, {}
    for conf in st.get("children", []):
        for entry in conf.get("standings", {}).get("entries", []):
            abbr = norm_team(entry["team"]["abbreviation"])
            stats = {s["name"]: float(s.get("value", 0)) for s in entry.get("stats", []) if "value" in s}
            ppg = stats.get("avgPointsFor", 114.0)
            oppg = stats.get("avgPointsAgainst", 114.0)
            team_ppg[abbr] = ppg
            team_oppg[abbr] = oppg
    lg_oppg = float(np.mean(list(team_oppg.values()))) if team_oppg else 114.0
    defm = {t: oppg / lg_oppg for t, oppg in team_oppg.items()}
    pace = {t: 100.0 * (team_ppg.get(t, lg_oppg) + team_oppg.get(t, lg_oppg)) / (2.0 * lg_oppg) for t in team_oppg}
    return defm, pace

def fetch_week8_schedule():
    dates = ["20261207", "20261208", "20261209", "20261210", "20261211", "20261212", "20261213"]
    sched = {}
    for d_idx, d in enumerate(dates):
        sb = get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d}")
        for ev in sb.get("events", []):
            comp = ev.get("competitions", [{}])[0]
            notes = " ".join(n.get("headline", "") for n in comp.get("notes", []))
            is_cup = 1.0 if ("Cup" in notes or d == "20261211") else 0.0
            comps = comp.get("competitors", [])
            if len(comps) != 2:
                continue
            t0 = norm_team(comps[0]["team"]["abbreviation"])
            t1 = norm_team(comps[1]["team"]["abbreviation"])
            h0 = 1.0 if comps[0].get("homeAway") == "home" else 0.0
            h1 = 1.0 if comps[1].get("homeAway") == "home" else 0.0
            sched.setdefault(t0, []).append((d, d_idx, t1, h0, is_cup))
            sched.setdefault(t1, []).append((d, d_idx, t0, h1, is_cup))
    return sched

if __name__ == "__main__":
    predict = train_and_evaluate_v4()
    defm, pace = fetch_live_defense()
    sched = fetch_week8_schedule()

    players_db = get_json("https://api.sleeper.app/v1/players/nba")
    matchups = get_json("https://api.sleeper.app/v1/league/1411447269626003456/matchups/8")
    r2 = next(m for m in matchups if m["roster_id"] == 2)
    r6 = next(m for m in matchups if m["roster_id"] == 6)
    all_pids = set(r2["players"] + r6["players"])

    hist = {pid: [] for pid in all_pids}
    mins = {pid: [] for pid in all_pids}
    for wk in range(1, 8):
        wstats = get_json(f"https://api.sleeper.app/v1/stats/nba/regular/2026/{wk}")
        for pid in all_pids:
            s = wstats.get(pid)
            if s and float(s.get("min", 0) or 0) > 5:
                hist[pid].append(calc_fpts(s))
                mins[pid].append(float(s["min"]))

    def build_player_games(pid):
        p = players_db.get(pid, {})
        name = p.get("full_name", pid)
        team = norm_team(p.get("team", ""))
        vals = hist[pid]
        mvals = mins[pid]
        savg = float(np.mean(vals)) if vals else 14.0
        ew5 = float(np.mean(vals[-2:])) if vals else savg
        ew10 = float(np.mean(vals[-4:])) if vals else savg
        rstd = max(4.5, min(11.0, float(np.std(vals, ddof=1)) * 1.35 if len(vals) >= 3 else 0.28 * savg + 1.8))
        emin = float(np.mean(mvals[-3:])) if mvals else 26.0
        gp = len(vals) * 3 + 2

        t_games = sorted(sched.get(team, []), key=lambda x: x[0])
        rem_games = [g for g in t_games if g[0] >= "20261210"]
        rows = []
        for d, d_idx, opp, home, is_cup in rem_games:
            # rest days from previous game
            prev = [g[1] for g in t_games if g[1] < d_idx]
            rest = min(4, d_idx - prev[-1]) if prev else 3
            tb2b = 1.0 if rest == 1 else 0.0
            opp_games = sorted(sched.get(opp, []), key=lambda x: x[0])
            oprev = [g[1] for g in opp_games if g[1] < d_idx]
            ob2b = 1.0 if (oprev and d_idx - oprev[-1] == 1) else 0.0
            g7d = sum(1 for g in t_games if d_idx - 6 <= g[1] < d_idx)
            alt = 1.0 if (home == 1.0 and team in ("DEN", "UTAH")) or (home == 0.0 and opp in ("DEN", "UTAH")) else 0.0
            dm = defm.get(opp, 1.0)
            tp = pace.get(team, 100.0)
            op = pace.get(opp, 100.0)
            lbl = f"{d[4:6]}/{d[6:]} {'vs' if home else '@'} {opp}" + (" [Cup]" if is_cup else "")
            rows.append((lbl, make_row(savg, ew5, ew10, rstd, emin, gp, home, rest, tb2b, ob2b, g7d, alt, dm, tp, op, 0.0, 0, is_cup)))
        return name, team, p.get("injury_status"), savg, rows

    rng = np.random.default_rng(2026)
    N = 60000

    def sim_gamma(mu, sd):
        cv = np.clip(sd / max(2.0, mu), 0.14, 0.80)
        return rng.gamma(1.0 / (cv ** 2), mu * (cv ** 2), size=N)

    def sim_dp_slot(preds_list, p_plays, bench_mu=None):
        n_g = len(preds_list)
        if n_g == 0:
            return np.zeros(N), [0.0]
        draws = [np.where(rng.random(N) < p_plays[i], sim_gamma(preds_list[i][0], preds_list[i][1]), 0.0) for i in range(n_g)]
        V = np.zeros(n_g)
        if bench_mu is not None:
            bench_d = sim_gamma(bench_mu, 6.0)
            V[-1] = 0.5 * float(np.mean(draws[-1])) + 0.5 * float(np.mean(np.maximum(draws[-1], bench_d)))
        else:
            V[-1] = float(np.mean(draws[-1]))
        for i in range(n_g - 2, -1, -1):
            V[i] = float(np.mean(np.maximum(draws[i], V[i + 1])))
        out = np.full(N, -1.0)
        for i in range(n_g - 1):
            take = (out < 0) & (draws[i] >= V[i + 1])
            out[take] = draws[i][take]
        rem = out < 0
        if bench_mu is not None:
            bench_d = sim_gamma(bench_mu, 6.0)
            use_b = rem & (rng.random(N) < 0.5) & (draws[-1] < bench_mu)
            out[use_b] = bench_d[use_b]
            out[out < 0] = draws[-1][out < 0]
        else:
            out[rem] = draws[-1][rem]
        return out, V

    print("\n=== TEAM JIRAKA — FULL V4 PREDICTIONS & DP CUTOFFS (THU–SUN) ===")
    j_preds = {}
    for pid in r2["players"]:
        name, team, inj, savg, rows = build_player_games(pid)
        if not rows or inj == "Out":
            continue
        Xp = np.array([r[1] for r in rows], dtype=float)
        mu, q16, q84, sd = predict(Xp)
        plist = list(zip(mu, sd))
        p_play = [0.65 if inj == "DTD" else 0.96] * len(rows)
        s_sim, V = sim_dp_slot(plist, p_play)
        j_preds[name] = (s_sim, V, plist, rows, inj)
        tag = f" [{inj}]" if inj else ""
        print(f"\n{name} ({team}{tag}) | Remaining EV = {V[0]:.2f}")
        for i, (lbl, _) in enumerate(rows):
            c_str = f"Lock >= {V[i+1]:.1f}" if i < len(rows) - 1 else "Final Game"
            print(f"  {lbl:<18}: Pred = {mu[i]:5.1f} | 68% = [{q16[i]:4.1f}, {q84[i]:4.1f}] | {c_str}")

    print("\n=== OPPONENT gpillai24 — FULL V4 PREDICTIONS (THU–SUN) ===")
    g_preds = {}
    for pid in r6["players"]:
        name, team, inj, savg, rows = build_player_games(pid)
        if not rows or inj == "Out":
            continue
        Xp = np.array([r[1] for r in rows], dtype=float)
        mu, q16, q84, sd = predict(Xp)
        plist = list(zip(mu, sd))
        p_play = [0.96] * len(rows)
        s_sim, V = sim_dp_slot(plist, p_play)
        g_preds[name] = (s_sim, V, plist, rows)
        print(f"  {name:24s} ({team}, {len(rows)}g): EV={V[0]:5.1f} | {[f'{r[0]}:{m:.1f}' for r, m in zip(rows, mu)]}")

    # Assemble Efficient 9 for jiraka (Tatum LOCKED 34.00)
    # Starters: Tatum(34.0), Towns, Castle(pass vs lock), Quickley, Hart, Bridges, WCJ, VanVleet (or Ball DTD), Mara
    j_other = (
        j_preds["Karl-Anthony Towns"][0]
        + j_preds["Immanuel Quickley"][0]
        + j_preds["Josh Hart"][0]
        + j_preds["Miles Bridges"][0]
        + j_preds["Wendell Carter Jr."][0]
        + j_preds["Fred VanVleet"][0]
        + j_preds["Aday Mara"][0]
    )
    j_pass_castle = 34.0 + j_other + j_preds["Stephon Castle"][0]
    j_lock_castle = 34.0 + j_other + 23.0
    j_pass_tatum = j_preds["Jayson Tatum"][0] + j_other + j_preds["Stephon Castle"][0]

    # Assemble Efficient 9 for gpillai24 (Okongwu 31.0, NAW 20.5 locked)
    g_tot = (
        31.0
        + 20.5
        + g_preds["Alperen Şengün"][0]
        + g_preds["Tyrese Maxey"][0]
        + g_preds["Dyson Daniels"][0]
        + g_preds["Paul George"][0]
        + g_preds["Cedric Coward"][0]
        + g_preds["Desmond Bane"][0]
        + g_preds["Daniss Jenkins"][0]
    )

    print("\n=== FULL V4 60,000-TRIAL MATCHUP ODDS ===")
    print(f"jiraka (Tatum 34.0 LOCK, Castle PASS): {j_pass_castle.mean():.1f} +/- {j_pass_castle.std():.1f} (10th-90th: {np.percentile(j_pass_castle,10):.1f}-{np.percentile(j_pass_castle,90):.1f}) | Win% = {np.mean(j_pass_castle > g_tot)*100:.1f}%")
    print(f"jiraka (Tatum 34.0 LOCK, Castle 23.0): {j_lock_castle.mean():.1f} +/- {j_lock_castle.std():.1f} | Win% = {np.mean(j_lock_castle > g_tot)*100:.1f}%")
    print(f"jiraka (Tatum PASS 2g, Castle PASS):   {j_pass_tatum.mean():.1f} +/- {j_pass_tatum.std():.1f} | Win% = {np.mean(j_pass_tatum > g_tot)*100:.1f}%")
    print(f"gpillai24 (post-Tue + Cup Final):      {g_tot.mean():.1f} +/- {g_tot.std():.1f} (10th-90th: {np.percentile(g_tot,10):.1f}-{np.percentile(g_tot,90):.1f})")
