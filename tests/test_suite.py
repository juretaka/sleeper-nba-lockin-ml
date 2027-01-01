"""Unit and integration tests for sleeper-nba-lockin-ml v6."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sleeper_lockin.data.espn import _parse_espn_odds, _pos_bucket
from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
from sleeper_lockin.engine.draft_analyzer import analyze_draft
from sleeper_lockin.engine.lockin_dp import (
    PlayerWeekPlan,
    optimize_lineup,
    simulate_skewed_draws,
    solve_ev_dp,
    solve_matchup_aware_cutoff,
)
from sleeper_lockin.engine.manager_history import analyze_manager_history
from sleeper_lockin.engine.team_guide import build_weekly_team_guide, render_weekly_gameplan_md
from sleeper_lockin.engine.trades import evaluate_trade
from sleeper_lockin.features import V6_FEATURES, build_live_player_features, engineer_causal_features
from sleeper_lockin.utils import calc_fpts_vec, normalize_name, normalize_team


def test_normalize_name_and_team():
    assert normalize_name("Alperen Şengün") == "alperen sengun"
    assert normalize_name("Wendell Carter Jr.") == "wendell carter"
    assert normalize_name("P.J. Washington") == "pj washington"
    assert normalize_team("SA") == "SAS"
    assert normalize_team("NY") == "NYK"
    assert normalize_team("UTAH") == "UTA"


def test_espn_odds_sign_and_pos_bucket():
    # Away favored (like NY -4.5 @ CHA) -> home_spread must be +4.5
    ou, hsp = _parse_espn_odds(
        {"overUnder": 208.5, "spread": 4.5, "homeTeamOdds": {"favorite": False}, "awayTeamOdds": {"favorite": True}},
        home_team="CHA",
        away_team="NYK",
    )
    assert ou == 208.5
    assert hsp == 4.5

    # Home favored -> home_spread must be -7.5
    ou2, hsp2 = _parse_espn_odds(
        {"overUnder": 234.0, "spread": 7.5, "homeTeamOdds": {"favorite": True}, "awayTeamOdds": {"favorite": False}},
        home_team="BOS",
        away_team="SAS",
    )
    assert ou2 == 234.0
    assert hsp2 == -7.5

    assert _pos_bucket("PG") == "G"
    assert _pos_bucket("C") == "C"
    assert _pos_bucket("PF") == "F"


def test_calc_fpts_vec_custom_and_bonuses():
    df = pd.DataFrame(
        [
            {"pts": 42, "reb": 12, "ast": 10, "stl": 1, "blk": 1, "fg3m": 4, "tov": 3},
            {"pts": 10, "reb": 10, "ast": 2, "stl": 0, "blk": 0, "fg3m": 0, "tov": 1},
        ]
    )
    res = calc_fpts_vec(df)
    assert np.allclose(res, [51.0, 17.0])
    res_custom = calc_fpts_vec(df, scoring={"pts": 1.0})
    assert np.allclose(res_custom, [72.0, 22.0])


def _make_synthetic_logs(n_games: int = 8) -> pd.DataFrame:
    dates = pd.date_range("2026-10-20", periods=n_games, freq="2D")
    rows = []
    for i, d in enumerate(dates):
        gid = f"g{i}"
        rows.append(
            {
                "game_id": gid,
                "game_date": d,
                "season": 2026,
                "player_id": "1",
                "player_name": "Karl-Anthony Towns",
                "player_key": "karl anthony towns",
                "team": "NYK",
                "opponent": "BOS",
                "home": 1.0,
                "starter": 1.0,
                "pos_bucket": "C",
                "minutes": 34.0,
                "pts": 28.0 + i,
                "reb": 11.0,
                "ast": 4.0,
                "stl": 1.0,
                "blk": 1.0,
                "fg3m": 3.0,
                "tov": 2.0,
                "fgm": 10.0,
                "fga": 18.0,
                "ftm": 5.0,
                "fta": 6.0,
                "vegas_total": 228.0,
                "team_spread": -4.0,
            }
        )
        rows.append(
            {
                "game_id": gid,
                "game_date": d,
                "season": 2026,
                "player_id": "2",
                "player_name": "Jalen Brunson",
                "player_key": "jalen brunson",
                "team": "NYK",
                "opponent": "BOS",
                "home": 1.0,
                "starter": 1.0,
                "pos_bucket": "G",
                "minutes": 35.0,
                "pts": 26.0,
                "reb": 3.0,
                "ast": 7.0,
                "stl": 1.0,
                "blk": 0.0,
                "fg3m": 2.0,
                "tov": 2.0,
                "fgm": 9.0,
                "fga": 19.0,
                "ftm": 6.0,
                "fta": 7.0,
                "vegas_total": 228.0,
                "team_spread": -4.0,
            }
        )
        rows.append(
            {
                "game_id": gid,
                "game_date": d,
                "season": 2026,
                "player_id": "3",
                "player_name": "Kristaps Porzingis",
                "player_key": "kristaps porzingis",
                "team": "BOS",
                "opponent": "NYK",
                "home": 0.0,
                "starter": 1.0,
                "pos_bucket": "C",
                "minutes": 30.0,
                "pts": 20.0,
                "reb": 8.0,
                "ast": 2.0,
                "stl": 1.0,
                "blk": 3.0,
                "fg3m": 2.0,
                "tov": 1.0,
                "fgm": 7.0,
                "fga": 14.0,
                "ftm": 4.0,
                "fta": 5.0,
                "vegas_total": 228.0,
                "team_spread": 4.0,
            }
        )
    return pd.DataFrame(rows)


def test_causal_features_no_future_leakage():
    df1 = _make_synthetic_logs(6)
    df2 = _make_synthetic_logs(8)
    df2.loc[df2["game_id"].isin(["g6", "g7"]), "pts"] = 99.0

    f1 = engineer_causal_features(df1)
    f2 = engineer_causal_features(df2)
    f2_early = f2[f2["game_id"].isin([f"g{i}" for i in range(6)])].reset_index(drop=True)

    for col in V6_FEATURES:
        assert np.allclose(f1[col].to_numpy(), f2_early[col].to_numpy()), f"Leakage detected in {col}"


def test_live_v6_features_injury_return_and_vegas():
    hist = _make_synthetic_logs(6)
    # Remove Brunson from games 3, 4, 5 so he missed 3 team games prior to upcoming
    hist_missed = hist[~((hist["player_key"] == "jalen brunson") & (hist["game_id"].isin(["g3", "g4", "g5"])))].copy()
    g5_date = hist["game_date"].max()
    upcoming = pd.DataFrame(
        [
            {
                "game_id": "g_next",
                "game_date": g5_date + pd.Timedelta(days=1),
                "team": "NYK",
                "opponent": "BOS",
                "home": 1.0,
                "vegas_total": 236.0,
                "team_spread": -6.0,
                "completed": False,
            }
        ]
    )
    live = build_live_player_features(
        history_df=hist_missed,
        upcoming_games_df=upcoming,
        player_team_map={"jalen brunson": "NYK", "karl anthony towns": "NYK"},
        injured_out_keys_by_team={"NYK": set(), "BOS": {"kristaps porzingis"}},
    )
    jb = live[live["player_key"] == "jalen brunson"].iloc[0]
    assert jb["player_games_missed_prior"] == 3.0
    assert jb["is_injury_return"] == 1.0
    assert jb["vegas_total"] == 236.0
    assert jb["abs_spread"] == 6.0
    assert jb["implied_team_total"] == 121.0
    assert jb["opp_rim_protector_out"] == 1.0
    for col in V6_FEATURES:
        assert np.isfinite(jb[col])


def test_skewed_draws_and_lockin_dp_monotonicity():
    rng = np.random.default_rng(7)
    draws = simulate_skewed_draws(30.0, 6.0, 12.0, n_sims=30_000, rng=rng)
    assert abs(float(np.mean(draws)) - 30.0) < 0.25
    assert float(np.min(draws)) >= 0.0
    # Upper tail should exceed lower tail due to asymmetric skew
    assert (np.percentile(draws, 84) - 30.0) > (30.0 - np.percentile(draws, 16))

    rem_draws, V = solve_ev_dp([(25.0, 6.0, 9.0), (25.0, 6.0, 9.0)], [1.0, 1.0], n_sims=10_000, rng=rng)
    assert V[0] > 25.0

    other = rng.normal(180.0, 20.0, size=10_000)
    opp_ahead = rng.normal(170.0, 20.0, size=10_000)
    opp_behind = rng.normal(240.0, 20.0, size=10_000)

    res_ahead = solve_matchup_aware_cutoff(22.0, rem_draws, other, opp_ahead)
    res_behind = solve_matchup_aware_cutoff(22.0, rem_draws, other, opp_behind)
    assert res_ahead["win_opt_cutoff"] < res_behind["win_opt_cutoff"]


def test_bipartite_lineup_and_trade_replacement():
    evs = {"p1": 40.0, "p2": 35.0, "p3": 20.0}
    pos = {"p1": ("C",), "p2": ("PG",), "p3": ("C",)}
    slots = ["PG", "C", "UTIL", "BN"]
    assign, bench = optimize_lineup(evs, slots, pos)
    assert len(assign) == 3
    assert bench == []
    assert dict(assign)["PG"] == "p2"

    players_db = {
        "a1": PlayerInfo("a1", "Player A1", "a1", "NYK", ("PG",), None, "ACT"),
        "a2": PlayerInfo("a2", "Player A2", "a2", "NYK", ("C",), None, "ACT"),
        "b1": PlayerInfo("b1", "Star B1", "b1", "BOS", ("PG", "C"), None, "ACT"),
        "fa1": PlayerInfo("fa1", "Waiver FA", "fa1", "MIA", ("SF",), None, "ACT"),
    }
    team_a = TeamState(1, "u1", "TeamA", 5, 2, 0, 1000, 900, ["a1", "a2"], [], [], {}, 1, 0)
    team_b = TeamState(2, "u2", "TeamB", 4, 3, 0, 950, 920, ["b1"], [], [], {}, 1, 0)
    snap = LeagueSnapshot(
        "L1", "Test", "2026", 8, "2026-10-20", 22, 6, 2,
        ["PG", "C"], {}, {1: team_a, 2: team_b}, players_db, {"a1", "a2", "b1"}, ["fa1"], {}
    )
    ros_df = pd.DataFrame(
        [
            {"player_id": "a1", "weekly_lockin_ev": 25.0, "healthy_weekly_ev": 25.0, "playoff_weekly_ev": 25.0, "playoff_healthy_ev": 25.0, "rostered": True},
            {"player_id": "a2", "weekly_lockin_ev": 22.0, "healthy_weekly_ev": 22.0, "playoff_weekly_ev": 22.0, "playoff_healthy_ev": 22.0, "rostered": True},
            {"player_id": "b1", "weekly_lockin_ev": 38.0, "healthy_weekly_ev": 38.0, "playoff_weekly_ev": 38.0, "playoff_healthy_ev": 38.0, "rostered": True},
            {"player_id": "fa1", "weekly_lockin_ev": 18.0, "healthy_weekly_ev": 18.0, "playoff_weekly_ev": 18.0, "playoff_healthy_ev": 18.0, "rostered": False},
        ]
    )
    tr = evaluate_trade(team_a, team_b, ["a1", "a2"], ["b1"], ros_df, snap)
    assert np.isclose(tr["a_delta_weekly_ev"], 9.0)


def test_3_lens_draft_analyzer_separates_injury_from_talent():
    players_db = {
        "p0": PlayerInfo("p0", "PickOne", "pickone", "DEN", ("C",), None, "ACT"),
        "p1": PlayerInfo("p1", "InjuredStar", "injuredstar", "NYK", ("C",), "Out", "ACT"),
        "p2": PlayerInfo("p2", "HealthyBust", "healthybust", "BOS", ("PG",), None, "ACT"),
        "p3": PlayerInfo("p3", "LateSteal", "latesteal", "SAS", ("SF",), None, "ACT"),
        "p4": PlayerInfo("p4", "WaiverGem", "waivergem", "MIA", ("SG",), None, "ACT"),
    }
    team_a = TeamState(1, "u1", "Alpha", 5, 2, 0, 1000, 900, ["p0", "p1", "p3"], [], [], {}, 1, 0)
    team_b = TeamState(2, "u2", "Beta", 4, 3, 0, 950, 920, ["p2"], [], [], {}, 1, 0)
    snap = LeagueSnapshot(
        "L1", "Test", "2026", 4, "2026-10-20", 22, 6, 2,
        ["PG", "SF", "C"], {}, {1: team_a, 2: team_b}, players_db, {"p0", "p1", "p2", "p3"}, ["p4"], {}
    )
    picks = [
        {"pick_no": 1, "round": 1, "roster_id": 1, "player_id": "p0"},
        {"pick_no": 2, "round": 1, "roster_id": 1, "player_id": "p1"},
        {"pick_no": 3, "round": 1, "roster_id": 2, "player_id": "p2"},
        {"pick_no": 4, "round": 2, "roster_id": 1, "player_id": "p3"},
    ]
    adp_map = {
        "p0": {"adp_std": 1.0, "preseason_proj_fpts": 35.0},
        "p1": {"adp_std": 2.0, "preseason_proj_fpts": 35.0},
        "p2": {"adp_std": 3.0, "preseason_proj_fpts": 32.0},
        "p3": {"adp_std": 10.0, "preseason_proj_fpts": 15.0},
        "p4": {"adp_std": 80.0, "preseason_proj_fpts": 10.0},
    }
    dates = pd.to_datetime(["2026-10-21", "2026-10-28", "2026-11-04", "2026-11-11"])
    rows = []
    for idx_d, d in enumerate(dates):
        # p0 plays all 4 weeks at 32 fpts
        rows.append({"game_id": f"g_{idx_d}_DEN", "game_date": d, "season": 2026, "player_id": "p0", "player_name": "PickOne", "player_key": "pickone", "team": "DEN", "opponent": "ORL", "home": 1.0, "minutes": 34.0, "pts": 64.0, "reb": 0.0, "ast": 0.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0})
        # p1 plays ONLY week 0 (49 fpts w/ bonuses), then injured for 3 weeks
        if idx_d == 0:
            rows.append({"game_id": f"g_{idx_d}_NYK", "game_date": d, "season": 2026, "player_id": "p1", "player_name": "InjuredStar", "player_key": "injuredstar", "team": "NYK", "opponent": "ORL", "home": 1.0, "minutes": 34.0, "pts": 90.0, "reb": 0.0, "ast": 0.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0})
        # p2 plays all 4 weeks poorly (12 fpts)
        rows.append({"game_id": f"g_{idx_d}_BOS", "game_date": d, "season": 2026, "player_id": "p2", "player_name": "HealthyBust", "player_key": "healthybust", "team": "BOS", "opponent": "ORL", "home": 1.0, "minutes": 28.0, "pts": 24.0, "reb": 0.0, "ast": 0.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0})
        # p3 plays all 4 weeks strong (36 fpts)
        rows.append({"game_id": f"g_{idx_d}_SAS", "game_date": d, "season": 2026, "player_id": "p3", "player_name": "LateSteal", "player_key": "latesteal", "team": "SAS", "opponent": "ORL", "home": 1.0, "minutes": 32.0, "pts": 72.0, "reb": 0.0, "ast": 0.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0})
        # p4 undrafted gem (32 fpts)
        rows.append({"game_id": f"g_{idx_d}_MIA", "game_date": d, "season": 2026, "player_id": "p4", "player_name": "WaiverGem", "player_key": "waivergem", "team": "MIA", "opponent": "ORL", "home": 1.0, "minutes": 30.0, "pts": 64.0, "reb": 0.0, "ast": 0.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0})

    hist_df = pd.DataFrame(rows)
    res = analyze_draft(snap, hist_df, picks, adp_map, replacement_weekly_ev=18.0)
    pdf = res["picks_df"]
    p0 = pdf[pdf["player_id"] == "p0"].iloc[0]
    p1 = pdf[pdf["player_id"] == "p1"].iloc[0]
    p2 = pdf[pdf["player_id"] == "p2"].iloc[0]
    p3 = pdf[pdf["player_id"] == "p3"].iloc[0]

    # Round.Pick notation (num_teams=2 -> #1=1.1, #2=1.2, #4=2.2)
    assert p0["round_pick"] == "1.1"
    assert p1["round_pick"] == "1.2"
    assert p3["round_pick"] == "2.2"
    assert pd.notna(p0["actual_rank_combined"])
    assert pd.notna(p1["rank_vs_adp_combined"])
    assert pd.notna(p1["rank_vs_adp_healthy"])

    # InjuredStar has 25% availability, elite healthy weekly avg (49.0 w/ 40p+50p bonuses), negative injury drag
    assert p1["availability_pct"] == 25.0
    assert p1["healthy_weekly_avg"] == 49.0
    assert p1["injury_drag_fpts"] < 0.0
    assert p1["verdict"] == "Injured (Elite When Healthy)"
    # HealthyBust has 100% availability and negative healthy surplus
    assert p2["availability_pct"] == 100.0
    assert p2["healthy_surplus_wk"] < 0.0
    assert "healthy_grade" in res["team_grades_df"].columns


def test_weekly_team_guide_generation():
    players_db = {
        "p1": PlayerInfo("p1", "Guard Star", "guardstar", "NYK", ("PG",), None, "ACT"),
        "p2": PlayerInfo("p2", "Opp Center", "oppcenter", "BOS", ("C",), None, "ACT"),
    }
    team_a = TeamState(1, "u1", "Alpha", 5, 2, 0, 1000, 900, ["p1"], ["p1"], [], {"p1": 23.0}, 1, 23.0)
    team_b = TeamState(2, "u2", "Beta", 4, 3, 0, 950, 920, ["p2"], ["p2"], [], {"p2": 18.0}, 1, 18.0)
    snap = LeagueSnapshot(
        "L1", "Test", "2026", 8, "2026-10-20", 22, 6, 2,
        ["PG", "C"], {}, {1: team_a, 2: team_b}, players_db, {"p1", "p2"}, [], {}
    )
    rng = np.random.default_rng(1)
    p1_plan = PlayerWeekPlan(
        player_id="p1",
        player_name="Guard Star",
        player_key="guardstar",
        team="NYK",
        positions=("PG",),
        injury_status=None,
        slot="PG",
        status="PLAYED_OPEN",
        sleeper_score=23.0,
        remaining_games=[
            {
                "game_id": "g1",
                "date": "2026-12-11",
                "label": "12/11 vs BOS [Cup]",
                "mu": 24.0,
                "q16": 17.0,
                "q84": 32.0,
                "sd": 7.5,
                "down_sd": 7.0,
                "up_sd": 8.0,
                "pred_minutes": 34.0,
                "vegas_total": 232.0,
                "implied_team_total": 118.0,
                "abs_spread": 4.0,
                "vac": 0.4,
                "defm": 1.02,
                "dvpm": 1.07,
            },
            {
                "game_id": "g2",
                "date": "2026-12-13",
                "label": "12/13 @ MIA",
                "mu": 22.0,
                "q16": 15.0,
                "q84": 29.0,
                "sd": 7.0,
                "down_sd": 7.0,
                "up_sd": 7.0,
                "pred_minutes": 33.0,
                "vegas_total": 220.0,
                "implied_team_total": 110.0,
                "abs_spread": 2.0,
                "vac": 0.0,
                "defm": 0.99,
                "dvpm": 0.98,
            },
        ],
        ev_total=28.0,
        ev_cutoff_next=28.0,
        win_opt_cutoff=22.0,
        p_win_lock=0.80,
        p_win_pass=0.75,
        win_prob_delta=0.05,
        recommendation="LOCK",
        draws=rng.normal(28.0, 5.0, size=1000),
    )
    p2_plan = PlayerWeekPlan(
        player_id="p2",
        player_name="Opp Center",
        player_key="oppcenter",
        team="BOS",
        positions=("C",),
        injury_status=None,
        slot="C",
        status="PLAYED_OPEN",
        sleeper_score=18.0,
        remaining_games=[
            {
                "game_id": "g1",
                "date": "2026-12-11",
                "label": "12/11 @ NYK [Cup]",
                "mu": 22.0,
                "q16": 15.0,
                "q84": 30.0,
                "sd": 7.5,
                "down_sd": 7.0,
                "up_sd": 8.0,
                "pred_minutes": 31.0,
                "vegas_total": 232.0,
                "implied_team_total": 114.0,
                "abs_spread": 4.0,
                "vac": 0.0,
                "defm": 1.0,
                "dvpm": 1.0,
            }
        ],
        ev_total=22.0,
        ev_cutoff_next=22.0,
        win_opt_cutoff=None,
        p_win_lock=None,
        p_win_pass=None,
        win_prob_delta=None,
        recommendation="PASS (EV)",
        draws=rng.normal(22.0, 5.0, size=1000),
    )
    matchup = {
        "my": {"team": team_a, "plans": {"p1": p1_plan}, "starter_ids": ["p1"], "bench_ids": [], "mean": 28.0, "sd": 5.0, "p10": 21.0, "p90": 35.0},
        "opp": {"team": team_b, "plans": {"p2": p2_plan}, "starter_ids": ["p2"], "bench_ids": [], "mean": 22.0, "sd": 5.0, "p10": 15.0, "p90": 29.0},
        "win_prob": 0.78,
        "margin_mean": 6.0,
        "decisions": [{"player_id": "p1", "ev_cutoff": 28.0, "win_opt_cutoff": 22.0, "win_prob_delta": 0.05, "recommendation": "LOCK"}],
    }
    ros_df = pd.DataFrame([
        {"player_id": "p1", "weekly_lockin_ev": 28.0},
        {"player_id": "p2", "weekly_lockin_ev": 22.0},
    ])
    guide = build_weekly_team_guide(snap, matchup, ros_df=ros_df)
    assert "Protect the Floor" in guide["posture"]["label"]
    assert len(guide["daily_slate"]) == 2
    assert len(guide["player_cards"]) == 1
    assert "NBA Cup" in guide["player_cards"][0]["games"][0]["tags"]
    assert "Smash DvP" in guide["player_cards"][0]["games"][0]["tags"]
    md = render_weekly_gameplan_md(guide)
    assert "Week 8 Team Analysis & Per-Game Guide" in md
    assert "Guard Star" in md


def test_manager_history_allplay_luck_and_lockin_skill():
    players_db = {
        "p1": PlayerInfo("p1", "Alpha Player", "alpha player", "NYK", ("PG",), None, "ACT"),
        "p2": PlayerInfo("p2", "Beta Player", "beta player", "BOS", ("C",), None, "ACT"),
    }
    # 2 games in 2026 Wk 1:
    # Alpha Player scores [30.0 (60 pts), 15.0 (30 pts)] -> Oracle=30, Passive=15
    # Beta Player scores [10.0 (20 pts), 25.0 (50 pts)] -> Oracle=25, Passive=25
    hist_df = pd.DataFrame(
        [
            {"game_id": "g1", "game_date": "2026-10-21", "season": 2026, "player_id": "p1", "player_name": "Alpha Player", "player_key": "alpha player", "team": "NYK", "opponent": "MIA", "home": 1.0, "minutes": 32, "pts": 60, "reb": 0, "ast": 0, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
            {"game_id": "g2", "game_date": "2026-10-23", "season": 2026, "player_id": "p1", "player_name": "Alpha Player", "player_key": "alpha player", "team": "NYK", "opponent": "ORL", "home": 1.0, "minutes": 30, "pts": 30, "reb": 0, "ast": 0, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
            {"game_id": "g3", "game_date": "2026-10-21", "season": 2026, "player_id": "p2", "player_name": "Beta Player", "player_key": "beta player", "team": "BOS", "opponent": "DET", "home": 1.0, "minutes": 30, "pts": 20, "reb": 0, "ast": 0, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
            {"game_id": "g4", "game_date": "2026-10-23", "season": 2026, "player_id": "p2", "player_name": "Beta Player", "player_key": "beta player", "team": "BOS", "opponent": "CHA", "home": 1.0, "minutes": 34, "pts": 50, "reb": 0, "ast": 0, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
        ]
    )
    # Manager Smart locked 34.0 (30+40p/50p bonus=34) vs Passive 15.0!
    # Manager Dud locked 10.0 on Beta Player (missed 29.0 w/ bonus=29)!
    #Wait: let's keep pts <= 38 so no bonus triggers:
    # pts=60 gave 30 + 2 + 2 = 34.0, pts=30 gave 15.0; pts=20 gave 10.0, pts=50 gave 25 + 2 + 2 = 29.0
    weekly_records = [
        {
            "season": "2026", "league_id": "L1", "week": 1, "is_playoff": False,
            "owner_id": "u1", "manager": "SmartLocker", "roster_id": 1, "matchup_id": 1,
            "points": 34.0, "opp_points": 10.0, "h2h_win": 1.0,
            "active_slots": 1, "total_slots": 2, "optimal_points": 34.0,
            "starters": ["p1"], "starters_points": [34.0], "players": ["p1"],
        },
        {
            "season": "2026", "league_id": "L1", "week": 1, "is_playoff": False,
            "owner_id": "u2", "manager": "DudLocker", "roster_id": 2, "matchup_id": 1,
            "points": 10.0, "opp_points": 34.0, "h2h_win": 0.0,
            "active_slots": 1, "total_slots": 2, "optimal_points": 10.0,
            "starters": ["p2"], "starters_points": [10.0], "players": ["p2"],
        },
    ]
    res = analyze_manager_history(
        weekly_records, season_filter="current", history_df=hist_df, players_db=players_db
    )
    sdf = res["summary_df"]
    mat = res["matrix_df"]

    assert np.isclose(sdf["allplay_win_pct"].mean(), 50.0)
    assert np.isclose(sdf["schedule_luck_wins"].sum(), 0.0)
    assert np.isclose(mat.loc["SmartLocker", "DudLocker"] + mat.loc["DudLocker", "SmartLocker"], 100.0)

    sm = sdf[sdf["manager"] == "SmartLocker"].iloc[0]
    dd = sdf[sdf["manager"] == "DudLocker"].iloc[0]
    # Active slot normalization: 34.0 on 1/2 slots -> norm_weekly_fpts = 68.0
    assert sm["norm_weekly_fpts"] == 68.0
    assert sm["oracle_capture_pct"] == 100.0
    assert sm["skill_vs_passive_wk"] == 19.0  # 34.0 - 15.0
    assert sm["perfect_lock_pct"] == 100.0
    assert dd["dud_trap_pct"] == 100.0
    assert dd["skill_vs_passive_wk"] == -19.0  # 10.0 - 29.0


def test_ui_table_gradients_handles_all_modes_and_edge_cases():
    from pandas.io.formats.style import Styler

    from sleeper_lockin.ui_helpers import apply_table_gradients

    df = pd.DataFrame(
        {
            "Rank": [1, 2, 3],
            "Delta": [5.0, 0.0, -4.0],
            "Score": [10.0, np.nan, 30.0],
            "Const": [4.0, 4.0, 4.0],
            "Grade": ["A+", "C", "OUT"],
        }
    )
    styler = apply_table_gradients(
        df,
        diverging_cols=["Delta", "MissingCol"],
        seq_cols=["Score", "Const"],
        reverse_cols=["Rank"],
        badge_cols=["Grade"],
    )
    assert isinstance(styler, Styler)
    # Numeric dtypes preserved for sorting
    assert pd.api.types.is_numeric_dtype(styler.data["Delta"])
    assert pd.api.types.is_numeric_dtype(styler.data["Score"])
    html_out = styler.to_html()
    assert "rgba(16, 185, 129" in html_out
    assert "rgba(239, 68, 68" in html_out
    assert "rgba(56, 189, 248" in html_out

    # Empty DataFrame safety
    empty_df = pd.DataFrame(columns=["Rank", "Delta"])
    empty_styler = apply_table_gradients(empty_df, diverging_cols=["Delta"], reverse_cols=["Rank"])
    assert isinstance(empty_styler, Styler)
    assert empty_styler.to_html()


def test_web_api_endpoints_and_static_assets():
    from fastapi.testclient import TestClient

    from sleeper_lockin.web.server import app

    client = TestClient(app)

    # Static assets
    assert client.get("/").status_code == 200
    assert "LOCK-IN PRO" in client.get("/").text
    assert client.get("/static/styles.css").status_code == 200
    r_tables = client.get("/static/tables.js")
    assert r_tables.status_code == 200
    assert "sleepercdn.com" not in r_tables.text
    assert client.get("/static/charts.js").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/assets/logos/bos.png").status_code == 200

    # Health & Bootstrap
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_boot = client.get("/api/bootstrap")
    assert r_boot.status_code == 200
    boot = r_boot.json()
    assert len(boot["teams"]) >= 2
    assert boot["live_week"] >= 1
    assert boot["week_start"] and boot["week_end"]
    assert boot["is_live_week"] is True
    assert len(boot["weeks"]) >= 24
    user = boot["selected_user"]
    partner = next(t["display_name"] for t in boot["teams"] if t["display_name"] != user)

    # Core analytical endpoints + persistent two-sided locks
    r_locks_init = client.get("/api/locks")
    assert r_locks_init.status_code == 200
    assert "locks_by_roster" in r_locks_init.json()

    r_matchup = client.post("/api/matchup", json={"user": user, "locked_overrides": {}, "opp_locked_overrides": {}})
    assert r_matchup.status_code == 200
    m_json = r_matchup.json()
    assert "decisions" in m_json and "lineup" in m_json
    assert "my_lock_rows" in m_json and "opp_lock_rows" in m_json
    if m_json.get("win_prob") is not None:
        assert "win_prob_low" in m_json and "win_prob_high" in m_json and "margin_sd" in m_json
        assert 0.0 <= m_json["win_prob_low"] <= m_json["win_prob"] <= m_json["win_prob_high"] <= 1.0
    if m_json["my_lock_rows"]:
        assert "ev_range" in m_json["my_lock_rows"][0]
        assert "rem_schedule" in m_json["my_lock_rows"][0]
    assert "my_court_rows" in m_json and "opp_court_rows" in m_json
    assert "today_date" in m_json and len(str(m_json["today_date"])) == 10
    if m_json["my_court_rows"]:
        c0 = m_json["my_court_rows"][0]
        assert "positions" in c0 and isinstance(c0["positions"], list)
        assert "is_starter" in c0 and isinstance(c0["is_starter"], bool)
        assert "is_ir" in c0 and isinstance(c0["is_ir"], bool)
        if c0.get("rem_games_detail"):
            assert "date" in c0["rem_games_detail"][0]

    r_lmu = client.get("/api/league/matchups", params={"user": user})
    assert r_lmu.status_code == 200
    lmu = r_lmu.json()
    assert "matchups" in lmu and "leaderboard" in lmu and "teams" in lmu and "pairwise_win_prob" in lmu
    assert len(lmu["leaderboard"]) >= 2

    # Test PUT -> GET -> DELETE on /api/locks for my_roster_id without mutating live lock_states.json
    my_rid = m_json["my_roster_id"]
    if m_json["my_lock_rows"]:
        from sleeper_lockin.config import load_config

        lock_path = load_config().lock_states_path
        orig_bytes = lock_path.read_bytes() if lock_path.exists() else None
        try:
            test_pid = m_json["my_lock_rows"][0]["player_id"]
            r_put = client.put("/api/locks", json={"roster_id": my_rid, "player_id": test_pid, "locked": True})
            assert r_put.status_code == 200
            assert r_put.json()["locks_by_roster"][str(my_rid)][str(test_pid)] is True
        finally:
            if orig_bytes is not None:
                lock_path.write_bytes(orig_bytes)
            elif lock_path.exists():
                lock_path.unlink()

    r_guide = client.post("/api/guide", json={"user": user, "locked_overrides": {}})
    assert r_guide.status_code == 200
    assert "daily_slate" in r_guide.json() and "markdown" in r_guide.json()

    r_waivers = client.get("/api/waivers", params={"user": user})
    assert r_waivers.status_code == 200
    assert "rows" in r_waivers.json()

    r_ros = client.get("/api/ros", params={"user": user})
    assert r_ros.status_code == 200
    ros_json = r_ros.json()
    assert "ros" not in ros_json and "rows" in ros_json and user in ros_json["team_rosters"]

    give_a = [ros_json["team_rosters"][user][0]["player_id"]] if ros_json["team_rosters"][user] else []
    give_b = [ros_json["team_rosters"][partner][0]["player_id"]] if ros_json["team_rosters"][partner] else []
    r_trade = client.post(
        "/api/trade/evaluate",
        json={"user": user, "partner": partner, "give_a_ids": give_a, "give_b_ids": give_b},
    )
    assert r_trade.status_code == 200
    assert "a_delta_weekly_ev" in r_trade.json()

    r_rank = client.get("/api/rankings")
    assert r_rank.status_code == 200
    assert len(r_rank.json()["rows"]) >= 2

    r_hist = client.get("/api/history", params={"season": "current"})
    assert r_hist.status_code == 200
    h_json = r_hist.json()
    assert "summary" in h_json and "matrix" in h_json and "opt_matrix" in h_json
    if h_json["summary"]:
        assert "opt_allplay_rank" in h_json["summary"][0]
        assert "avg_roster_oracle_max" in h_json["summary"][0]

    r_draft = client.get("/api/draft")
    assert r_draft.status_code == 200
    assert "picks" in r_draft.json() and "team_grades" in r_draft.json()

    r_bt = client.get("/api/backtest")
    assert r_bt.status_code == 200
    assert "ready" in r_bt.json()


def test_manager_history_optimal_locking_bench_and_slot_constraints():
    players_db = {
        "pg_star": PlayerInfo("pg_star", "Guard A", "guard a", "NYK", ("PG",), None, "ACT"),
        "c_star": PlayerInfo("c_star", "Center A", "center a", "DEN", ("C",), None, "ACT"),
        "c_bench_big": PlayerInfo("c_bench_big", "Bench Center", "bench center", "MEM", ("C",), None, "ACT"),
        "pg_bench_up": PlayerInfo("pg_bench_up", "Bench Guard", "bench guard", "SAC", ("PG",), None, "ACT"),
        "opp_pg": PlayerInfo("opp_pg", "Opp PG", "opp pg", "BOS", ("PG",), None, "ACT"),
        "opp_c": PlayerInfo("opp_c", "Opp C", "opp c", "MIA", ("C",), None, "ACT"),
    }
    # 2026 Wk 1 (no bonuses: pts < 40 and no 10+ DD/TD? Remember 1pt=0.5, wait 30 pts -> 15 FPTS, 40p bonus is >=40 pts)
    # Keep stats purely in points < 38:
    # guard a: [20pts=10.0, 24pts=12.0] -> max 12.0
    # center a: [10pts=5.0, 36pts=18.0] -> max 18.0
    # bench center: [32pts=16.0] -> CANNOT legally replace guard a (12.0) when slots=['PG','C'] because center a already holds 18.0!
    # bench guard: [30pts=15.0] -> CAN legally upgrade PG slot (15.0 vs 12.0, +3.0)!
    # So Manager A ("MisLocker"): started pg_star (locked 10.0) & c_star (locked 5.0) => Actual=15.0, Starter Oracle=12+18=30.0, Full Roster Slot Oracle=15+18=33.0!
    # Notice if slot constraints were ignored, bench center (16.0) would push Full Roster Oracle to 16+18=34.0 instead of 33.0!
    # Manager B ("GoodLocker"): started opp_pg (locked 20pts=10.0, max 10.0) & opp_c (locked 24pts=12.0, max 12.0) => Actual=22.0, Starter Oracle=22.0, Full Roster Oracle=22.0!
    hist_df = pd.DataFrame(
        [
            {"game_id": "a1", "game_date": "2026-10-21", "season": 2026, "player_id": "pg_star", "player_name": "Guard A", "player_key": "guard a", "team": "NYK", "opponent": "BOS", "home": 1.0, "minutes": 30, "pts": 20, "reb": 0, "ast": 0, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
            {"game_id": "a2", "game_date": "2026-10-23", "season": 2026, "player_id": "pg_star", "player_name": "Guard A", "player_key": "guard a", "team": "NYK", "opponent": "ORL", "home": 1.0, "minutes": 30, "pts": 24, "reb": 0, "ast": 0, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
            {"game_id": "c1", "game_date": "2026-10-21", "season": 2026, "player_id": "c_star", "player_name": "Center A", "player_key": "center a", "team": "DEN", "opponent": "LAL", "home": 1.0, "minutes": 30, "pts": 10, "reb": 0, "ast": 0, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
            {"game_id": "c2", "game_date": "2026-10-23", "season": 2026, "player_id": "c_star", "player_name": "Center A", "player_key": "center a", "team": "DEN", "opponent": "PHX", "home": 1.0, "minutes": 32, "pts": 36, "reb": 0, "ast": 0, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
            {"game_id": "bc1", "game_date": "2026-10-22", "season": 2026, "player_id": "c_bench_big", "player_name": "Bench Center", "player_key": "bench center", "team": "MEM", "opponent": "DAL", "home": 1.0, "minutes": 28, "pts": 32, "reb": 0, "ast": 0, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
            {"game_id": "bg1", "game_date": "2026-10-22", "season": 2026, "player_id": "pg_bench_up", "player_name": "Bench Guard", "player_key": "bench guard", "team": "SAC", "opponent": "UTA", "home": 1.0, "minutes": 28, "pts": 30, "reb": 0, "ast": 0, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
            {"game_id": "op1", "game_date": "2026-10-21", "season": 2026, "player_id": "opp_pg", "player_name": "Opp PG", "player_key": "opp pg", "team": "BOS", "opponent": "NYK", "home": 0.0, "minutes": 30, "pts": 20, "reb": 0, "ast": 0, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
            {"game_id": "oc1", "game_date": "2026-10-21", "season": 2026, "player_id": "opp_c", "player_name": "Opp C", "player_key": "opp c", "team": "MIA", "opponent": "DET", "home": 1.0, "minutes": 30, "pts": 24, "reb": 0, "ast": 0, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
        ]
    )
    weekly_records = [
        {
            "season": "2026", "league_id": "L1", "week": 1, "is_playoff": False,
            "owner_id": "uA", "manager": "MisLocker", "roster_id": 1, "matchup_id": 1,
            "points": 15.0, "opp_points": 22.0, "h2h_win": 0.0,
            "active_slots": 2, "total_slots": 2, "optimal_points": 15.0,
            "starters": ["pg_star", "c_star"], "starters_points": [10.0, 5.0],
            "players": ["pg_star", "c_star", "c_bench_big", "pg_bench_up"],
        },
        {
            "season": "2026", "league_id": "L1", "week": 1, "is_playoff": False,
            "owner_id": "uB", "manager": "GoodLocker", "roster_id": 2, "matchup_id": 1,
            "points": 22.0, "opp_points": 15.0, "h2h_win": 1.0,
            "active_slots": 2, "total_slots": 2, "optimal_points": 22.0,
            "starters": ["opp_pg", "opp_c"], "starters_points": [10.0, 12.0],
            "players": ["opp_pg", "opp_c"],
        },
    ]

    res = analyze_manager_history(
        weekly_records,
        season_filter="current",
        history_df=hist_df,
        players_db=players_db,
        roster_positions=["PG", "C", "BN", "BN"],
    )
    sdf = res["summary_df"]
    opt_mat = res["opt_matrix_df"]

    mis = sdf[sdf["manager"] == "MisLocker"].iloc[0]
    good = sdf[sdf["manager"] == "GoodLocker"].iloc[0]

    # Actual: GoodLocker (#1, 22.0) beat MisLocker (#2, 15.0)
    assert good["allplay_rank"] == 1
    assert mis["allplay_rank"] == 2

    # Slot-constrained Full Roster Max: PG=BenchGuard(15.0) + C=CenterA(18.0) = 33.0 (BenchCenter 16.0 blocked by slot rules!)
    assert mis["avg_oracle_max"] == 30.0
    assert mis["avg_roster_oracle_max"] == 33.0
    assert mis["bench_swap_left_wk"] == 3.0

    # Under Optimal Locking, MisLocker jumps from #2 -> #1 (Shift = +1) and flips H2H to 1-0!
    assert mis["opt_allplay_rank"] == 1
    assert mis["opt_rank_delta"] == 1
    assert mis["opt_h2h_record"] == "1-0"
    assert good["opt_allplay_rank"] == 2
    assert good["opt_rank_delta"] == -1
    assert good["opt_h2h_record"] == "0-1"
    assert opt_mat.loc["MisLocker", "GoodLocker"] == 100.0


def test_core_imports_without_web_frameworks():
    """Verify headless Gemini/cloud sandboxes can run core ML & engines without web frameworks."""
    import subprocess
    import sys

    code = (
        "import importlib.abc, sys\n"
        "BLOCKED = {'fastapi', 'uvicorn', 'starlette', 'streamlit', 'plotly'}\n"
        "class Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'Blocked web package: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import sleeper_lockin\n"
        "import sleeper_lockin.cli\n"
        "import sleeper_lockin.snapshot_store\n"
        "import sleeper_lockin.model\n"
        "import sleeper_lockin.brief\n"
        "import sleeper_lockin.engine.lockin_dp\n"
        "import sleeper_lockin.engine.team_guide\n"
        "import sleeper_lockin.engine.waivers\n"
        "import sleeper_lockin.engine.trades\n"
        "import sleeper_lockin.engine.power_rankings\n"
        "import sleeper_lockin.engine.manager_history\n"
        "import sleeper_lockin.engine.draft_analyzer\n"
        "import sleeper_lockin.engine.backtest\n"
        "print('HEADLESS_OK', sleeper_lockin.__version__)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"STDERR: {proc.stderr}"
    assert "HEADLESS_OK" in proc.stdout


def test_lock_state_store_persistence_and_opp_overrides(tmp_path):
    from sleeper_lockin.config import load_config
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.engine.lockin_dp import analyze_matchup
    from sleeper_lockin.lock_store import LockStateStore
    from sleeper_lockin.model import LockInHybridModel

    # 1. Disk persistence across separate LockStateStore instances
    store_path = tmp_path / "lock_states.json"
    store_a = LockStateStore(store_path)
    store_a.set_player_lock("L1", "2026", 8, 1, "p1", True)
    store_a.set_player_lock("L1", "2026", 8, 2, "p2", True)

    store_b = LockStateStore(store_path)
    assert store_b.get_roster_locks("L1", "2026", 8, 1) == {"p1": True}
    assert store_b.get_roster_locks("L1", "2026", 8, 2) == {"p2": True}
    store_b.set_player_lock("L1", "2026", 8, 1, "p1", None)
    assert store_b.get_roster_locks("L1", "2026", 8, 1) == {}
    store_b.clear_roster_locks("L1", "2026", 8, roster_id=2)
    assert store_b.get_week_locks("L1", "2026", 8) == {}

    # 2. Expired/passed prior game (sleeper_pts=0.0) classifies UPCOMING + opp locks collapse opp variance
    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    players_db = {
        "p_my": PlayerInfo("p_my", "My Guard", "my guard", "NYK", ("PG",), None, "ACT"),
        "p_opp": PlayerInfo("p_opp", "Opp Big", "opp big", "BOS", ("C",), None, "ACT"),
    }
    team_my = TeamState(
        roster_id=1, owner_id="u1", display_name="MyTeam", wins=4, losses=3, ties=0, fpts=1000.0, fpts_against=950.0,
        players=["p_my"], starters=["p_my"], reserve=[], players_points={"p_my": 0.0},
        matchup_id=1, points=0.0,
    )
    team_opp = TeamState(
        roster_id=2, owner_id="u2", display_name="OppTeam", wins=4, losses=3, ties=0, fpts=1000.0, fpts_against=950.0,
        players=["p_opp"], starters=["p_opp"], reserve=[], players_points={"p_opp": 45.0},
        matchup_id=1, points=45.0,
    )
    snap = LeagueSnapshot(
        league_id="L1", league_name="Test", season="2026", week=8, num_teams=2,
        playoff_week_start=20, playoff_teams=2, season_start_date="2026-10-20",
        roster_positions=["PG", "C"], scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
        teams={1: team_my, 2: team_opp}, players_db=players_db, rostered_ids={"p_my", "p_opp"},
        free_agent_ids=[], injured_out_keys_by_team={},
    )
    hist_df = pd.DataFrame([
        # Earlier week-8 game for p_my that Sleeper already passed/cleared (players_points=0.0!)
        {"game_id": "g_past1", "game_date": "2026-12-08", "season": 2026, "player_id": "p_my", "player_name": "My Guard", "player_key": "my guard", "team": "NYK", "opponent": "DET", "home": 1.0, "minutes": 32, "pts": 22, "reb": 4, "ast": 6, "stl": 1, "blk": 0, "fg3m": 2, "tov": 2, "fgm": 8, "fga": 16, "ftm": 4, "fta": 5, "pos_bucket": "G", "starter": 1, "vegas_total": 222.0, "team_spread": -3.0},
        {"game_id": "g_past2", "game_date": "2026-12-09", "season": 2026, "player_id": "p_opp", "player_name": "Opp Big", "player_key": "opp big", "team": "BOS", "opponent": "MIA", "home": 1.0, "minutes": 34, "pts": 44, "reb": 12, "ast": 4, "stl": 1, "blk": 2, "fg3m": 2, "tov": 2, "fgm": 16, "fga": 26, "ftm": 10, "fta": 12, "pos_bucket": "C", "starter": 1, "vegas_total": 220.0, "team_spread": -4.0},
    ])
    wk_sched = pd.DataFrame([
        {"game_id": "g_past1", "game_date": pd.Timestamp("2026-12-08"), "team": "NYK", "opponent": "DET", "home": 1.0, "completed": True, "is_nba_cup": False, "vegas_total": 222.0, "team_spread": -3.0},
        {"game_id": "g_past2", "game_date": pd.Timestamp("2026-12-09"), "team": "BOS", "opponent": "MIA", "home": 1.0, "completed": True, "is_nba_cup": False, "vegas_total": 220.0, "team_spread": -4.0},
        {"game_id": "g_fut1", "game_date": pd.Timestamp("2026-12-12"), "team": "NYK", "opponent": "ORL", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 218.0, "team_spread": -2.0},
        {"game_id": "g_fut2", "game_date": pd.Timestamp("2026-12-12"), "team": "BOS", "opponent": "CHA", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 224.0, "team_spread": -6.0},
    ])

    res_open = analyze_matchup(team_my, team_opp, snap, hist_df, wk_sched, model, n_sims=2000, seed=42)
    assert res_open["my"]["plans"]["p_my"].status == "UPCOMING"
    assert res_open["opp"]["plans"]["p_opp"].status == "PLAYED_OPEN"

    res_opp_locked = analyze_matchup(
        team_my, team_opp, snap, hist_df, wk_sched, model, opp_locked_overrides={"p_opp": True}, n_sims=2000, seed=42
    )
    assert res_opp_locked["opp"]["plans"]["p_opp"].status == "LOCKED_USER"
    assert res_opp_locked["opp"]["mean"] == 45.0
    assert res_opp_locked["opp"]["sd"] == 0.0


def test_bench_and_new_pickup_not_falsely_locked():
    import pytest
    from sleeper_lockin.config import load_config
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.engine.lockin_dp import analyze_team_week
    from sleeper_lockin.model import LockInHybridModel

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    # Reproduces Danny Wolf scenario: 2 earlier week-8 games [27.0, 34.5],
    # sleeper players_points shows 27.0, currently on bench AND picked up 2026-12-11 09:01 UTC.
    players_db = {
        "starter_g": PlayerInfo("starter_g", "Starter Guard", "starter guard", "NYK", ("PG",), None, "ACT"),
        "wolf": PlayerInfo("wolf", "Danny Wolf", "danny wolf", "BKN", ("C", "PF", "SF"), None, "ACT"),
        "bench_done": PlayerInfo("bench_done", "Bench Done", "bench done", "MIA", ("SG",), None, "ACT"),
    }
    add_ms = int(pd.Timestamp("2026-12-11T09:01:00Z").timestamp() * 1000)
    team = TeamState(
        roster_id=2,
        owner_id="u2",
        display_name="jiraka",
        wins=5,
        losses=2,
        ties=0,
        fpts=1200.0,
        fpts_against=1100.0,
        players=["starter_g", "wolf", "bench_done"],
        starters=["starter_g"],
        reserve=[],
        players_points={"starter_g": 30.0, "wolf": 27.0, "bench_done": 21.0},
        matchup_id=1,
        points=30.0,
    )
    snap = LeagueSnapshot(
        league_id="L1",
        league_name="Test",
        season="2026",
        week=8,
        season_start_date="2026-10-20",
        playoff_week_start=20,
        playoff_teams=2,
        num_teams=2,
        roster_positions=["PG", "PF", "UTIL", "BN"],
        scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
        teams={2: team},
        players_db=players_db,
        rostered_ids={"starter_g", "wolf", "bench_done"},
        free_agent_ids=[],
        injured_out_keys_by_team={},
        added_at_by_roster={2: {"wolf": add_ms}},
    )
    hist_df = pd.DataFrame([
        {"game_id": "g_nyk_1", "game_date": "2026-12-08", "season": 2026, "player_id": "starter_g", "player_name": "Starter Guard", "player_key": "starter guard", "team": "NYK", "opponent": "DET", "home": 1.0, "minutes": 32, "pts": 30, "reb": 5, "ast": 8, "stl": 1, "blk": 0, "fg3m": 2, "tov": 2, "fgm": 10, "fga": 20, "ftm": 8, "fta": 9, "pos_bucket": "G", "starter": 1, "vegas_total": 222.0, "team_spread": -3.0},
        {"game_id": "g_bkn_1", "game_date": "2026-12-08", "season": 2026, "player_id": "wolf", "player_name": "Danny Wolf", "player_key": "danny wolf", "team": "BKN", "opponent": "ORL", "home": 1.0, "minutes": 26, "pts": 26, "reb": 8, "ast": 3, "stl": 1, "blk": 1, "fg3m": 2, "tov": 2, "fgm": 9, "fga": 17, "ftm": 6, "fta": 7, "pos_bucket": "F", "starter": 1, "vegas_total": 216.0, "team_spread": 4.0},
        {"game_id": "g_bkn_2", "game_date": "2026-12-10", "season": 2026, "player_id": "wolf", "player_name": "Danny Wolf", "player_key": "danny wolf", "team": "BKN", "opponent": "CHI", "home": 0.0, "minutes": 30, "pts": 35, "reb": 9, "ast": 4, "stl": 1, "blk": 1, "fg3m": 2, "tov": 1, "fgm": 13, "fga": 22, "ftm": 7, "fta": 8, "pos_bucket": "F", "starter": 1, "vegas_total": 226.0, "team_spread": 2.0},
        {"game_id": "g_mia_1", "game_date": "2026-12-09", "season": 2026, "player_id": "bench_done", "player_name": "Bench Done", "player_key": "bench done", "team": "MIA", "opponent": "BOS", "home": 1.0, "minutes": 25, "pts": 24, "reb": 4, "ast": 4, "stl": 1, "blk": 0, "fg3m": 2, "tov": 2, "fgm": 8, "fga": 16, "ftm": 6, "fta": 7, "pos_bucket": "G", "starter": 1, "vegas_total": 220.0, "team_spread": -2.0},
    ])
    wk_sched = pd.DataFrame([
        {"game_id": "g_nyk_1", "game_date": pd.Timestamp("2026-12-08"), "team": "NYK", "opponent": "DET", "home": 1.0, "completed": True, "is_nba_cup": False, "vegas_total": 222.0, "team_spread": -3.0},
        {"game_id": "g_bkn_1", "game_date": pd.Timestamp("2026-12-08"), "team": "BKN", "opponent": "ORL", "home": 1.0, "completed": True, "is_nba_cup": False, "vegas_total": 216.0, "team_spread": 4.0},
        {"game_id": "g_bkn_2", "game_date": pd.Timestamp("2026-12-10"), "team": "BKN", "opponent": "CHI", "home": 0.0, "completed": True, "is_nba_cup": False, "vegas_total": 226.0, "team_spread": 2.0},
        {"game_id": "g_mia_1", "game_date": pd.Timestamp("2026-12-09"), "team": "MIA", "opponent": "BOS", "home": 1.0, "completed": True, "is_nba_cup": False, "vegas_total": 220.0, "team_spread": -2.0},
        {"game_id": "g_nyk_2", "game_date": pd.Timestamp("2026-12-12"), "team": "NYK", "opponent": "CHA", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 225.0, "team_spread": -7.0},
        {"game_id": "g_bkn_3", "game_date": pd.Timestamp("2026-12-12"), "team": "BKN", "opponent": "TOR", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 220.0, "team_spread": 3.0},
    ])

    res = analyze_team_week(team, snap, hist_df, wk_sched, model, n_sims=2000, seed=42)
    wolf_plan = res["plans"]["wolf"]
    assert wolf_plan.can_lock_prior is False
    assert wolf_plan.status == "UPCOMING"
    assert wolf_plan.lock_ineligible_reason == "New Pickup (Bench)"
    assert np.std(wolf_plan.draws) > 0.5  # future uncertainty preserved, NOT locked flat at 27.0

    # Bench player whose week finished does NOT get credit for 21.0 bench score
    bd_plan = res["plans"]["bench_done"]
    assert bd_plan.can_lock_prior is False
    assert bd_plan.ev_total == 0.0
    assert bd_plan.recommendation == "INELIGIBLE"

    # Even if user moves Danny Wolf into starters after the pickup, pre-pickup games remain ineligible!
    team.starters = ["starter_g", "wolf"]
    res_moved = analyze_team_week(team, snap, hist_df, wk_sched, model, n_sims=2000, seed=42)
    wolf_moved = res_moved["plans"]["wolf"]
    assert wolf_moved.can_lock_prior is False
    assert wolf_moved.status == "UPCOMING"
    assert wolf_moved.lock_ineligible_reason == "New Pickup"


def test_lock_store_slot_persistence_and_pinned_lineup_optimization(tmp_path):
    from sleeper_lockin.engine.lockin_dp import eligible_slots_for_player, optimize_lineup
    from sleeper_lockin.lock_store import LockStateStore

    store_path = tmp_path / "lock_states.json"
    store_a = LockStateStore(store_path)
    store_a.set_player_lock("L1", "2026", 8, 1, "p_flex", True, slot="C")
    store_a.set_player_lock("L1", "2026", 8, 2, "p_opp", True)

    store_b = LockStateStore(store_path)
    assert store_b.get_roster_locks("L1", "2026", 8, 1) == {"p_flex": True}
    assert store_b.get_roster_locked_slots("L1", "2026", 8, 1) == {"p_flex": "C"}
    assert store_b.get_roster_lock_entries("L1", "2026", 8, 1) == {
        "p_flex": {"locked": True, "slot": "C"}
    }
    assert store_b.get_roster_locked_slots("L1", "2026", 8, 2) == {}

    # Switching back to Auto clears the pinned slot while keeping locked=True
    store_b.set_player_lock("L1", "2026", 8, 1, "p_flex", True, slot=None)
    assert store_b.get_roster_locks("L1", "2026", 8, 1) == {"p_flex": True}
    assert store_b.get_roster_locked_slots("L1", "2026", 8, 1) == {}

    # Pinned slot consumption inside optimize_lineup
    roster_slots = ["PF", "C", "BN"]
    evs = {"p_flex": 40.0, "p_center": 35.0, "p_pf": 30.0}
    pos = {"p_flex": ("PF", "C"), "p_center": ("C",), "p_pf": ("PF",)}

    assert eligible_slots_for_player(("PF", "C"), ["PG", "SG", "PF", "F", "C", "UTIL", "BN"]) == [
        "PF", "F", "C", "UTIL"
    ]

    # Unpinned: p_flex takes PF (40) + p_center takes C (35) = 75
    assign_auto, bench_auto = optimize_lineup(evs, roster_slots, pos)
    assert dict(assign_auto) == {"PF": "p_flex", "C": "p_center"}
    assert bench_auto == ["p_pf"]

    # Pinned p_flex -> C: consumes C so p_center (35) MUST be benched and p_pf (30) fills PF!
    assign_pin, bench_pin = optimize_lineup(
        evs, roster_slots, pos, pinned_slots={"p_flex": "C"}, must_start_pids={"p_flex"}
    )
    assert dict(assign_pin) == {"PF": "p_pf", "C": "p_flex"}
    assert bench_pin == ["p_center"]


def test_same_day_lag_not_auto_locked_and_explicit_unlock_override(tmp_path):
    import pytest
    from sleeper_lockin.config import load_config
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.engine.lockin_dp import analyze_team_week
    from sleeper_lockin.lock_store import LockStateStore
    from sleeper_lockin.model import LockInHybridModel

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    nba_today = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=11)).tz_localize(None).normalize()
    g1_date = nba_today - pd.Timedelta(days=3)
    g2_today = nba_today
    g3_fut = nba_today + pd.Timedelta(days=2)

    players_db = {
        "castle": PlayerInfo("castle", "Stephon Castle", "stephon castle", "SAS", ("PG", "SG"), None, "ACT"),
    }
    team = TeamState(
        roster_id=2,
        owner_id="u2",
        display_name="jiraka",
        wins=5,
        losses=2,
        ties=0,
        fpts=1200.0,
        fpts_against=1100.0,
        players=["castle"],
        starters=["castle"],
        reserve=[],
        players_points={"castle": 23.0},
        matchup_id=1,
        points=23.0,
    )
    snap = LeagueSnapshot(
        league_id="L1",
        league_name="Test",
        season="2026",
        week=8,
        season_start_date=str((nba_today - pd.Timedelta(days=50)).date()),
        playoff_week_start=20,
        playoff_teams=2,
        num_teams=2,
        roster_positions=["PG", "BN"],
        scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
        teams={2: team},
        players_db=players_db,
        rostered_ids={"castle"},
        free_agent_ids=[],
        injured_out_keys_by_team={},
    )
    hist_today = pd.DataFrame([
        {"game_id": "g_sas_1", "game_date": g1_date, "season": 2026, "player_id": "castle", "player_name": "Stephon Castle", "player_key": "stephon castle", "team": "SAS", "opponent": "MEM", "home": 1.0, "minutes": 30, "pts": 26, "reb": 4, "ast": 4, "stl": 1, "blk": 0, "fg3m": 2, "tov": 1, "fgm": 10, "fga": 18, "ftm": 4, "fta": 5, "pos_bucket": "G", "starter": 1, "vegas_total": 225.0, "team_spread": -2.0},
        {"game_id": "g_sas_2", "game_date": g2_today, "season": 2026, "player_id": "castle", "player_name": "Stephon Castle", "player_key": "stephon castle", "team": "SAS", "opponent": "BOS", "home": 0.0, "minutes": 28, "pts": 15, "reb": 5, "ast": 5, "stl": 0, "blk": 0, "fg3m": 1, "tov": 1, "fgm": 6, "fga": 15, "ftm": 2, "fta": 2, "pos_bucket": "G", "starter": 1, "vegas_total": 224.0, "team_spread": 5.0},
    ])
    # Stale schedule still marks today's game completed=False!
    wk_sched_stale = pd.DataFrame([
        {"game_id": "g_sas_1", "game_date": g1_date, "team": "SAS", "opponent": "MEM", "home": 1.0, "completed": True, "is_nba_cup": False, "vegas_total": 225.0, "team_spread": -2.0},
        {"game_id": "g_sas_2", "game_date": g2_today, "team": "SAS", "opponent": "BOS", "home": 0.0, "completed": False, "is_nba_cup": True, "vegas_total": 224.0, "team_spread": 5.0},
        {"game_id": "g_sas_3", "game_date": g3_fut, "team": "SAS", "opponent": "LAC", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 222.0, "team_spread": -1.0},
    ])

    # 1. Today's game is deduplicated out of remaining_games and same-day Sleeper lag is NOT auto-locked
    res_today = analyze_team_week(team, snap, hist_today, wk_sched_stale, model, n_sims=2000, seed=42)
    p_today = res_today["plans"]["castle"]
    assert len(p_today.remaining_games) == 1
    assert p_today.remaining_games[0]["game_id"] == "g_sas_3"
    assert p_today.status == "PLAYED_OPEN"

    # 2. If second game was on a PRIOR NBA slate day (before nba_today), auto-detects LOCKED_EARLIER,
    #    and explicit locked=False persisted in LockStateStore overrides it back to PLAYED_OPEN.
    g2_past = nba_today - pd.Timedelta(days=1)
    hist_past = hist_today.copy()
    hist_past.loc[hist_past["game_id"] == "g_sas_2", "game_date"] = g2_past
    wk_sched_past = wk_sched_stale.copy()
    wk_sched_past.loc[wk_sched_past["game_id"] == "g_sas_2", "game_date"] = g2_past
    wk_sched_past.loc[wk_sched_past["game_id"] == "g_sas_2", "completed"] = True

    res_auto = analyze_team_week(team, snap, hist_past, wk_sched_past, model, n_sims=2000, seed=42)
    assert res_auto["plans"]["castle"].status == "LOCKED_EARLIER"

    store = LockStateStore(tmp_path / "lock_states.json")
    store.set_player_lock("L1", "2026", 8, 2, "castle", False)
    locks_loaded = LockStateStore(tmp_path / "lock_states.json").get_roster_locks("L1", "2026", 8, 2)
    assert locks_loaded == {"castle": False}

    res_unlocked = analyze_team_week(
        team, snap, hist_past, wk_sched_past, model, locked_overrides=locks_loaded, n_sims=2000, seed=42
    )
    assert res_unlocked["plans"]["castle"].status == "PLAYED_OPEN"


def test_slot_recommendation_respects_flexibility_posture_and_occupied_slots():
    from sleeper_lockin.data.sleeper import PlayerInfo, TeamState
    from sleeper_lockin.engine.lockin_dp import PlayerWeekPlan, evaluate_lock_slot_options

    rng = np.random.default_rng(123)
    n_sims = 1200

    # Case A: PF occupied by locked teammate; target is C/PF (cur=25);
    # bench PG has huge ceiling draw so keeping UTIL open rescues bench PG!
    plans_a = {
        "locked_pf": PlayerWeekPlan("locked_pf", "Locked PF", "locked pf", "BOS", ("PF",), None, "PF", "LOCKED_USER", 34.0, [], 34.0, None, None, None, None, None, "LOCKED", np.full(n_sims, 34.0)),
        "target_cp": PlayerWeekPlan("target_cp", "Target C/PF", "target cp", "ORL", ("C", "PF"), None, "C", "PLAYED_OPEN", 25.0, [{"mu": 18.0}], 25.0, 20.0, None, None, None, None, "LOCK", rng.normal(18.0, 5.0, n_sims)),
        "guard_star": PlayerWeekPlan("guard_star", "Bench Guard", "bench guard", "SAS", ("PG",), None, "BN", "UPCOMING", 0.0, [{"mu": 24.0}], 24.0, None, None, None, None, None, "UPCOMING", rng.normal(24.0, 9.0, n_sims)),
        "weak_sf": PlayerWeekPlan("weak_sf", "Weak SF", "weak sf", "MIA", ("SF",), None, "BN", "UPCOMING", 0.0, [{"mu": 19.0}], 19.0, None, None, None, None, None, "UPCOMING", rng.normal(19.0, 6.0, n_sims)),
    }
    team_a = TeamState(1, "u1", "MyTeam", 5, 2, 0, 1000, 900, list(plans_a.keys()), ["locked_pf", "target_cp", "weak_sf"], [], {}, 1, 59.0)
    tot_a = plans_a["locked_pf"].draws + np.full(n_sims, 25.0) + plans_a["guard_star"].draws
    my_res_a = {
        "team": team_a,
        "plans": plans_a,
        "effective_pinned_slots": {"locked_pf": "PF"},
        "must_start_pids": ["locked_pf"],
        "total_draws": tot_a,
    }
    opp_tot = rng.normal(76.0, 6.0, n_sims)

    eval_safe = evaluate_lock_slot_options("target_cp", my_res_a, ["PF", "C", "UTIL", "BN"], opp_tot=opp_tot, baseline_win_prob=0.80, n_eval_sims=n_sims)
    assert eval_safe["posture"] == "safe"
    assert eval_safe["posture_label"] == "Protect Floor"
    by_slot = {o["slot"]: o for o in eval_safe["options"]}
    assert by_slot["PF"]["available"] is False
    # C leaves UTIL open for guard_star & weak_sf to compete -> strictly higher Flex EV than locking UTIL!
    assert eval_safe["best_slot"] == "C"
    assert by_slot["C"]["flex_ev"] > by_slot["UTIL"]["flex_ev"]

    eval_risky = evaluate_lock_slot_options("target_cp", my_res_a, ["PF", "C", "UTIL", "BN"], opp_tot=opp_tot, baseline_win_prob=0.25, n_eval_sims=n_sims)
    assert eval_risky["posture"] == "risky"
    assert eval_risky["posture_label"] == "Hunt Ceiling"

    # Case B: Locking PF/C at C would bench a C-only starter (EV 35), whereas locking at PF lets both start
    plans_b = {
        "target_pfc": PlayerWeekPlan("target_pfc", "Flex Big", "flex big", "NYK", ("PF", "C"), None, "PF", "PLAYED_OPEN", 40.0, [{"mu": 30.0}], 40.0, 32.0, None, None, None, None, "LOCK", np.full(n_sims, 40.0)),
        "c_only": PlayerWeekPlan("c_only", "Pure Center", "pure center", "DET", ("C",), None, "C", "UPCOMING", 0.0, [{"mu": 35.0}], 35.0, None, None, None, None, None, "UPCOMING", rng.normal(35.0, 5.0, n_sims)),
        "pf_bench": PlayerWeekPlan("pf_bench", "Bench Forward", "bench forward", "BKN", ("PF",), None, "BN", "UPCOMING", 0.0, [{"mu": 15.0}], 15.0, None, None, None, None, None, "UPCOMING", rng.normal(15.0, 4.0, n_sims)),
    }
    team_b = TeamState(1, "u1", "MyTeam", 5, 2, 0, 1000, 900, list(plans_b.keys()), ["target_pfc", "c_only"], [], {}, 1, 40.0)
    my_res_b = {
        "team": team_b,
        "plans": plans_b,
        "effective_pinned_slots": {},
        "must_start_pids": [],
        "total_draws": np.full(n_sims, 75.0),
    }
    eval_block = evaluate_lock_slot_options("target_pfc", my_res_b, ["PF", "C", "BN"], opp_tot=rng.normal(68.0, 8.0, n_sims), baseline_win_prob=0.52, n_eval_sims=n_sims)
    assert eval_block["posture"] == "balanced"
    assert eval_block["best_slot"] == "PF"
    b_map = {o["slot"]: o for o in eval_block["options"]}
    assert b_map["PF"]["static_ev"] > b_map["C"]["static_ev"] + 15.0


def test_holistic_lock_plans_resolve_slot_collisions_and_rank_approaches(tmp_path):
    from collections import Counter
    import pytest
    from sleeper_lockin.config import load_config
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.engine.lockin_dp import (
        PlayerWeekPlan,
        analyze_matchup,
        evaluate_holistic_lock_plans,
    )
    from sleeper_lockin.lock_store import LockStateStore
    from sleeper_lockin.model import LockInHybridModel

    rng = np.random.default_rng(77)
    n_sims = 1500
    # Roster: ["PG", "PF", "C", "UTIL"] where PF is ALREADY locked; 2 open C/PF players (c1=24, c2=22)
    # and 1 open PG player (g1=28) with modest future games -> locking C1+C2+G1 is optimal & assigns C + UTIL (zero C collision!)
    plans = {
        "pf_locked": PlayerWeekPlan("pf_locked", "Locked PF", "locked pf", "BOS", ("PF",), None, "PF", "LOCKED_USER", 34.0, [], 34.0, None, None, None, None, None, "LOCKED", np.full(n_sims, 34.0)),
        "c1": PlayerWeekPlan("c1", "Center One", "center one", "ORL", ("C", "PF"), None, "C", "PLAYED_OPEN", 24.0, [{"mu": 17.0}], 24.0, 17.0, None, None, None, None, "LOCK", np.full(n_sims, 24.0)),
        "c2": PlayerWeekPlan("c2", "Center Two", "center two", "OKC", ("C", "PF"), None, "UTIL", "PLAYED_OPEN", 22.0, [{"mu": 15.0}], 22.0, 15.0, None, None, None, None, "LOCK", np.full(n_sims, 22.0)),
        "g1": PlayerWeekPlan("g1", "Guard One", "guard one", "TOR", ("PG", "SG"), None, "PG", "PLAYED_OPEN", 28.0, [{"mu": 19.0}], 28.0, 19.0, None, None, None, None, "LOCK", np.full(n_sims, 28.0)),
    }
    pass_draws = {
        "c1": rng.normal(17.0, 6.0, n_sims),
        "c2": rng.normal(15.0, 6.0, n_sims),
        "g1": rng.normal(19.0, 7.0, n_sims),
    }
    pass_ev = {"c1": 17.0, "c2": 15.0, "g1": 19.0}
    team = TeamState(1, "u1", "MyTeam", 5, 2, 0, 1000, 900, list(plans.keys()), list(plans.keys()), [], {}, 1, 108.0)
    my_res = {
        "team": team,
        "plans": plans,
        "effective_pinned_slots": {"pf_locked": "PF"},
        "must_start_pids": ["pf_locked"],
        "open_pass_draws": pass_draws,
        "open_pass_ev": pass_ev,
        "total_draws": np.full(n_sims, 108.0),
    }
    opp_tot = rng.normal(92.0, 9.0, n_sims)
    roster_pos = ["PG", "PF", "C", "UTIL", "BN"]

    hol = evaluate_holistic_lock_plans(my_res, roster_pos, opp_tot=opp_tot, n_screen_sims=n_sims)
    assert hol["total_feasible_combos"] == 8  # 2^3 subsets, all collision-free once PF is excluded via C+UTIL
    assert len(hol["plans"]) >= 2

    # Every plan respects remaining slot capacities (max 1 PG, 1 C, 1 UTIL; 0 PF left!)
    avail_cap = Counter(["PG", "C", "UTIL"])
    for pl in hol["plans"]:
        used = Counter(l["slot"] for l in pl["locks"])
        for slot_name, cnt in used.items():
            assert cnt <= avail_cap[slot_name], f"Slot collision on {slot_name} in {pl}"

    # Optimal plan locks c1, c2, g1 without both c1 and c2 claiming C
    rec_slots = hol["recommended_slot_by_pid"]
    assert set(rec_slots.keys()) == {"c1", "c2", "g1"}
    assert rec_slots["g1"] == "PG"
    assert sorted([rec_slots["c1"], rec_slots["c2"]]) == ["C", "UTIL"]

    # Batch store persistence
    store = LockStateStore(tmp_path / "lock_states.json")
    rec_plan = hol["plans"][0]
    store.set_roster_locks_batch(
        "L1",
        "2026",
        8,
        1,
        [{"player_id": l["player_id"], "locked": True, "slot": l["slot"]} for l in rec_plan["locks"]],
    )
    reloaded = LockStateStore(tmp_path / "lock_states.json")
    assert reloaded.get_roster_locked_slots("L1", "2026", 8, 1) == rec_slots

    # End-to-end analyze_matchup reconciles individual LOCK decisions with collision-free slots
    cfg = load_config()
    if cfg.model_path.exists():
        model = LockInHybridModel.load(cfg.model_path)
        players_db = {
            "pf_locked": PlayerInfo("pf_locked", "Locked PF", "locked pf", "BOS", ("PF",), None, "ACT"),
            "c1": PlayerInfo("c1", "Center One", "center one", "ORL", ("C", "PF"), None, "ACT"),
            "c2": PlayerInfo("c2", "Center Two", "center two", "OKC", ("C", "PF"), None, "ACT"),
            "opp_c": PlayerInfo("opp_c", "Opp Center", "opp center", "MIA", ("C",), None, "ACT"),
        }
        t_my = TeamState(1, "u1", "MyTeam", 5, 2, 0, 1000, 900, ["pf_locked", "c1", "c2"], ["pf_locked", "c1", "c2"], [], {"pf_locked": 34.0, "c1": 28.0, "c2": 26.0}, 1, 88.0)
        t_opp = TeamState(2, "u2", "OppTeam", 4, 3, 0, 950, 920, ["opp_c"], ["opp_c"], [], {"opp_c": 22.0}, 1, 22.0)
        snap = LeagueSnapshot(
            "L1", "Test", "2026", 8, "2026-10-20", 22, 6, 2,
            ["PF", "C", "UTIL"], {"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
            {1: t_my, 2: t_opp}, players_db, set(players_db.keys()), [], {},
        )
        hist_df = pd.DataFrame([
            {"game_id": "g1", "game_date": "2026-12-08", "season": 2026, "player_id": "c1", "player_name": "Center One", "player_key": "center one", "team": "ORL", "opponent": "PHI", "home": 1.0, "minutes": 30, "pts": 30, "reb": 10, "ast": 2, "stl": 0, "blk": 1, "fg3m": 1, "tov": 2, "fgm": 11, "fga": 20, "ftm": 7, "fta": 8, "pos_bucket": "C", "starter": 1, "vegas_total": 220.0, "team_spread": -2.0},
            {"game_id": "g2", "game_date": "2026-12-08", "season": 2026, "player_id": "c2", "player_name": "Center Two", "player_key": "center two", "team": "OKC", "opponent": "TOR", "home": 1.0, "minutes": 28, "pts": 28, "reb": 9, "ast": 2, "stl": 0, "blk": 1, "fg3m": 1, "tov": 2, "fgm": 10, "fga": 18, "ftm": 7, "fta": 8, "pos_bucket": "C", "starter": 1, "vegas_total": 220.0, "team_spread": -4.0},
            {"game_id": "g3", "game_date": "2026-12-08", "season": 2026, "player_id": "opp_c", "player_name": "Opp Center", "player_key": "opp center", "team": "MIA", "opponent": "DET", "home": 1.0, "minutes": 30, "pts": 24, "reb": 8, "ast": 2, "stl": 0, "blk": 1, "fg3m": 0, "tov": 2, "fgm": 9, "fga": 18, "ftm": 6, "fta": 7, "pos_bucket": "C", "starter": 1, "vegas_total": 216.0, "team_spread": 1.0},
        ])
        wk_sched = pd.DataFrame([
            {"game_id": "gf1", "game_date": pd.Timestamp("2026-12-13"), "team": "ORL", "opponent": "ATL", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 222.0, "team_spread": -2.0},
            {"game_id": "gf2", "game_date": pd.Timestamp("2026-12-13"), "team": "OKC", "opponent": "SAS", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 224.0, "team_spread": -5.0},
            {"game_id": "gf3", "game_date": pd.Timestamp("2026-12-13"), "team": "MIA", "opponent": "BOS", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 218.0, "team_spread": 4.0},
        ])
        m_res = analyze_matchup(
            t_my, t_opp, snap, hist_df, wk_sched, model,
            locked_overrides={"pf_locked": True}, locked_slots={"pf_locked": "PF"},
            n_sims=1500, seed=42,
        )
        assert len(m_res["holistic_plans"]) >= 1
        lock_slots_recommended = [
            d["best_lock_slot"]
            for d in m_res["decisions"]
            if d["status"] == "PLAYED_OPEN" and d["recommendation"] == "LOCK"
        ]
        # Zero duplicate claims on the single C slot!
        assert len(lock_slots_recommended) == len(set(lock_slots_recommended))


def test_league_week_analysis_and_per_game_cutoffs():
    import pytest
    from sleeper_lockin.config import load_config
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.engine.lockin_dp import analyze_league_week
    from sleeper_lockin.model import LockInHybridModel

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    players_db = {
        "a1": PlayerInfo("a1", "Alpha Guard", "alpha guard", "NYK", ("PG",), None, "ACT"),
        "b1": PlayerInfo("b1", "Beta Big", "beta big", "BOS", ("C",), None, "ACT"),
        "c1": PlayerInfo("c1", "Gamma Wing", "gamma wing", "ORL", ("SF",), None, "ACT"),
        "d1": PlayerInfo("d1", "Delta Guard", "delta guard", "MIA", ("SG",), None, "ACT"),
    }
    teams = {
        1: TeamState(1, "u1", "Alpha", 5, 2, 0, 1000, 900, ["a1"], ["a1"], [], {"a1": 24.0}, 1, 24.0),
        2: TeamState(2, "u2", "Beta", 4, 3, 0, 950, 920, ["b1"], ["b1"], [], {}, 1, 0.0),
        3: TeamState(3, "u3", "Gamma", 3, 4, 0, 900, 930, ["c1"], ["c1"], [], {}, 2, 0.0),
        4: TeamState(4, "u4", "Delta", 2, 5, 0, 880, 960, ["d1"], ["d1"], [], {}, 2, 0.0),
    }
    snap = LeagueSnapshot(
        "L1", "Test", "2026", 8, "2026-10-20", 22, 4, 4,
        ["PG", "SG", "SF", "C", "UTIL"], {"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
        teams, players_db, set(players_db.keys()), [], {},
    )
    hist_df = pd.DataFrame([
        {"game_id": "gp1", "game_date": "2026-12-08", "season": 2026, "player_id": "a1", "player_name": "Alpha Guard", "player_key": "alpha guard", "team": "NYK", "opponent": "DET", "home": 1.0, "minutes": 32, "pts": 26, "reb": 4, "ast": 6, "stl": 1, "blk": 0, "fg3m": 2, "tov": 2, "fgm": 9, "fga": 18, "ftm": 6, "fta": 7, "pos_bucket": "G", "starter": 1, "vegas_total": 222.0, "team_spread": -3.0},
        {"game_id": "gp2", "game_date": "2026-12-08", "season": 2026, "player_id": "b1", "player_name": "Beta Big", "player_key": "beta big", "team": "BOS", "opponent": "TOR", "home": 1.0, "minutes": 30, "pts": 22, "reb": 10, "ast": 2, "stl": 0, "blk": 2, "fg3m": 1, "tov": 2, "fgm": 8, "fga": 15, "ftm": 5, "fta": 6, "pos_bucket": "C", "starter": 1, "vegas_total": 220.0, "team_spread": -4.0},
        {"game_id": "gp3", "game_date": "2026-12-08", "season": 2026, "player_id": "c1", "player_name": "Gamma Wing", "player_key": "gamma wing", "team": "ORL", "opponent": "PHI", "home": 1.0, "minutes": 29, "pts": 18, "reb": 6, "ast": 3, "stl": 1, "blk": 0, "fg3m": 2, "tov": 1, "fgm": 7, "fga": 14, "ftm": 2, "fta": 3, "pos_bucket": "F", "starter": 1, "vegas_total": 216.0, "team_spread": -1.0},
        {"game_id": "gp4", "game_date": "2026-12-08", "season": 2026, "player_id": "d1", "player_name": "Delta Guard", "player_key": "delta guard", "team": "MIA", "opponent": "CHA", "home": 1.0, "minutes": 28, "pts": 16, "reb": 3, "ast": 5, "stl": 1, "blk": 0, "fg3m": 2, "tov": 2, "fgm": 6, "fga": 14, "ftm": 2, "fta": 2, "pos_bucket": "G", "starter": 1, "vegas_total": 218.0, "team_spread": -2.0},
    ])
    wk_sched = pd.DataFrame([
        # Give Beta 2 upcoming games so game[0] has non-None ev_cutoff and game[1] has None
        {"game_id": "gf1", "game_date": pd.Timestamp("2026-12-12"), "team": "NYK", "opponent": "MIA", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 222.0, "team_spread": -3.0},
        {"game_id": "gf2", "game_date": pd.Timestamp("2026-12-12"), "team": "BOS", "opponent": "ORL", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 220.0, "team_spread": -4.0},
        {"game_id": "gf3", "game_date": pd.Timestamp("2026-12-13"), "team": "BOS", "opponent": "CHA", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 224.0, "team_spread": -6.0},
        {"game_id": "gf4", "game_date": pd.Timestamp("2026-12-12"), "team": "ORL", "opponent": "BOS", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 220.0, "team_spread": 4.0},
        {"game_id": "gf5", "game_date": pd.Timestamp("2026-12-12"), "team": "MIA", "opponent": "NYK", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 222.0, "team_spread": 3.0},
    ])

    lw = analyze_league_week(
        snap, hist_df, wk_sched, model,
        locks_by_roster={"1": {"a1": True}},
        n_sims=2000,
        seed=42,
    )
    assert len(lw["teams"]) == 4
    assert len(lw["matchups"]) == 2
    assert lw["teams"][1]["mean"] == 24.0
    assert lw["teams"][1]["sd"] == 0.0

    # Per-game DP cutoff populated on Beta's 1st upcoming game, None on final game
    b_rem = lw["teams"][2]["plans"]["b1"].remaining_games
    assert len(b_rem) == 2
    assert b_rem[0]["ev_cutoff"] is not None and b_rem[0]["ev_cutoff"] > 0.0
    assert b_rem[1]["ev_cutoff"] is None

    # Pairwise symmetry and valid All-Play %
    pw = lw["pairwise_win_prob"]
    assert abs((pw["1"]["2"] + pw["2"]["1"]) - 1.0) <= 0.02
    for rid in [1, 2, 3, 4]:
        assert 0.0 <= lw["allplay_win_pct"][rid] <= 100.0


def test_week_done_player_is_swappable_not_auto_locked():
    import pytest
    from sleeper_lockin.config import load_config
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.engine.lockin_dp import analyze_team_week
    from sleeper_lockin.model import LockInHybridModel

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    # Josh Hart finished Saturday with 9.0, Miles Bridges finished Saturday with 25.0,
    # while Aday Mara (19.0) & Sunday league games are still remaining.
    players_db = {
        "hart": PlayerInfo("hart", "Josh Hart", "josh hart", "NYK", ("SF", "PF"), None, "ACT"),
        "bridges": PlayerInfo("bridges", "Miles Bridges", "miles bridges", "CHA", ("SF", "PF"), None, "ACT"),
        "mara": PlayerInfo("mara", "Aday Mara", "aday mara", "OKC", ("C", "PF"), None, "ACT"),
    }
    team = TeamState(
        roster_id=2,
        owner_id="u2",
        display_name="jiraka",
        wins=5,
        losses=2,
        ties=0,
        fpts=1200.0,
        fpts_against=1100.0,
        players=["hart", "bridges", "mara"],
        starters=["bridges", "hart"],
        reserve=[],
        players_points={"hart": 9.0, "bridges": 25.0, "mara": 19.0},
        matchup_id=1,
        points=34.0,
    )
    snap = LeagueSnapshot(
        league_id="L1",
        league_name="Test",
        season="2026",
        week=8,
        season_start_date="2026-10-20",
        playoff_week_start=20,
        playoff_teams=2,
        num_teams=2,
        roster_positions=["SF", "UTIL", "BN"],
        scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
        teams={2: team},
        players_db=players_db,
        rostered_ids={"hart", "bridges", "mara"},
        free_agent_ids=[],
        injured_out_keys_by_team={},
    )
    hist_df = pd.DataFrame([
        {"game_id": "g1", "game_date": "2026-12-12", "season": 2026, "player_id": "hart", "player_name": "Josh Hart", "player_key": "josh hart", "team": "NYK", "opponent": "MIA", "home": 1.0, "minutes": 25, "pts": 12, "reb": 3, "ast": 1, "stl": 0, "blk": 0, "fg3m": 0, "tov": 1, "fgm": 5, "fga": 10, "ftm": 2, "fta": 2, "pos_bucket": "F", "starter": 1, "vegas_total": 220.0, "team_spread": -2.0},
        {"game_id": "g2", "game_date": "2026-12-12", "season": 2026, "player_id": "bridges", "player_name": "Miles Bridges", "player_key": "miles bridges", "team": "CHA", "opponent": "WAS", "home": 1.0, "minutes": 34, "pts": 30, "reb": 7, "ast": 3, "stl": 1, "blk": 0, "fg3m": 2, "tov": 2, "fgm": 11, "fga": 20, "ftm": 6, "fta": 7, "pos_bucket": "F", "starter": 1, "vegas_total": 224.0, "team_spread": -4.0},
        {"game_id": "g3", "game_date": "2026-12-09", "season": 2026, "player_id": "mara", "player_name": "Aday Mara", "player_key": "aday mara", "team": "OKC", "opponent": "POR", "home": 1.0, "minutes": 26, "pts": 20, "reb": 8, "ast": 1, "stl": 0, "blk": 2, "fg3m": 0, "tov": 1, "fgm": 8, "fga": 13, "ftm": 4, "fta": 5, "pos_bucket": "C", "starter": 1, "vegas_total": 222.0, "team_spread": -5.0},
    ])
    wk_sched_with_sun = pd.DataFrame([
        {"game_id": "g1", "game_date": pd.Timestamp("2026-12-12"), "team": "NYK", "opponent": "MIA", "home": 1.0, "completed": True, "is_nba_cup": False, "vegas_total": 220.0, "team_spread": -2.0},
        {"game_id": "g2", "game_date": pd.Timestamp("2026-12-12"), "team": "CHA", "opponent": "WAS", "home": 1.0, "completed": True, "is_nba_cup": False, "vegas_total": 224.0, "team_spread": -4.0},
        {"game_id": "g3", "game_date": pd.Timestamp("2026-12-09"), "team": "OKC", "opponent": "POR", "home": 1.0, "completed": True, "is_nba_cup": False, "vegas_total": 222.0, "team_spread": -5.0},
        {"game_id": "g4_sun", "game_date": pd.Timestamp("2026-12-13"), "team": "OKC", "opponent": "TOR", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 223.0, "team_spread": -6.0},
    ])

    res = analyze_team_week(team, snap, hist_df, wk_sched_with_sun, model, n_sims=2000, seed=42)
    p_hart = res["plans"]["hart"]
    p_bridges = res["plans"]["bridges"]

    # 1. Both finished Saturday while Sunday games remain -> WEEK_DONE (NOT pinned/auto-locked!)
    assert p_hart.status == "WEEK_DONE"
    assert p_bridges.status == "WEEK_DONE"
    assert "hart" not in res["effective_pinned_slots"]
    assert "bridges" not in res["effective_pinned_slots"]

    # 2. Optimizer swaps weak Josh Hart (9.0) out for Aday Mara (19.0+) in UTIL -> SWAP OUT vs KEEP
    assert p_hart.slot == "BN"
    assert p_hart.recommendation == "SWAP OUT"
    assert p_bridges.slot == "SF"
    assert p_bridges.recommendation == "KEEP"
    assert res["mean"] >= p_bridges.ev_total + res["plans"]["mara"].ev_total - 0.5

    # 3. Manual lock override still pins Hart if user intentionally locked him
    res_manual = analyze_team_week(
        team, snap, hist_df, wk_sched_with_sun, model,
        locked_overrides={"hart": True}, locked_slots={"hart": "UTIL"}, n_sims=2000, seed=42,
    )
    assert res_manual["plans"]["hart"].status == "LOCKED_USER"
    assert res_manual["plans"]["hart"].slot == "UTIL"

    # 4. Once ALL week games complete, finished players transition to FINAL
    wk_sched_all_done = wk_sched_with_sun.copy()
    wk_sched_all_done["completed"] = True
    res_end = analyze_team_week(team, snap, hist_df, wk_sched_all_done, model, n_sims=2000, seed=42)
    assert res_end["plans"]["hart"].status == "FINAL"


def test_bootstrap_week_override_preserves_live_week_and_metadata(monkeypatch):
    from fastapi.testclient import TestClient

    from sleeper_lockin.data.sleeper import LeagueSnapshot, TeamState
    from sleeper_lockin.web import server

    def _fake_bundles(cfg, week):
        wk = int(week or 9)
        t1 = TeamState(1, "u1", "Alpha", 5, 3, 0, 1200.0, 1100.0, [], [], [], {}, 1, 0.0)
        t2 = TeamState(2, "u2", "Beta", 4, 4, 0, 1150.0, 1140.0, [], [], [], {}, 1, 0.0)
        snap = LeagueSnapshot(
            league_id="L1",
            league_name="Test League",
            season="2026",
            week=wk,
            season_start_date="2026-10-20",
            playoff_week_start=22,
            playoff_teams=6,
            num_teams=2,
            roster_positions=["PG", "SG", "UTIL", "BN"],
            scoring_settings={"pts": 0.5},
            teams={1: t1, 2: t2},
            players_db={},
            rostered_ids=set(),
            free_agent_ids=[],
            injured_out_keys_by_team={},
            live_week=9,
        )
        return snap, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "2027-03-15", "2027-04-04"

    monkeypatch.setattr(server, "_load_snapshot_bundles", _fake_bundles)
    client = TestClient(server.app)

    r9 = client.get("/api/bootstrap")
    assert r9.status_code == 200
    b9 = r9.json()
    assert b9["week"] == 9
    assert b9["live_week"] == 9
    assert b9["is_live_week"] is True
    assert b9["week_start"] == "2026-12-14"
    assert b9["week_end"] == "2026-12-20"
    assert len(b9["weeks"]) == 24
    assert b9["weeks"][8]["is_live"] is True
    assert b9["weeks"][21]["is_playoff"] is True

    r8 = client.get("/api/bootstrap", params={"week": 8})
    assert r8.status_code == 200
    b8 = r8.json()
    assert b8["week"] == 8
    assert b8["live_week"] == 9
    assert b8["is_live_week"] is False
    assert b8["week_start"] == "2026-12-07"
    assert b8["week_end"] == "2026-12-13"


def test_fresh_week_zero_points_matchup_pipeline():
    import pytest

    from sleeper_lockin.config import load_config
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.engine.lockin_dp import analyze_matchup
    from sleeper_lockin.model import LockInHybridModel

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    players_db = {
        "a1": PlayerInfo("a1", "Alpha Guard", "alpha guard", "NYK", ("PG", "SG"), None, "ACT"),
        "b1": PlayerInfo("b1", "Beta Wing", "beta wing", "BOS", ("SF", "PF"), None, "ACT"),
    }
    team_a = TeamState(1, "u1", "Alpha", 5, 3, 0, 1200.0, 1100.0, ["a1"], ["a1"], [], {}, 1, 0.0)
    team_b = TeamState(2, "u2", "Beta", 4, 4, 0, 1150.0, 1160.0, ["b1"], ["b1"], [], {}, 1, 0.0)
    snap = LeagueSnapshot(
        league_id="L1",
        league_name="Test",
        season="2026",
        week=9,
        season_start_date="2026-10-20",
        playoff_week_start=22,
        playoff_teams=6,
        num_teams=2,
        roster_positions=["PG", "SF", "UTIL", "BN"],
        scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
        teams={1: team_a, 2: team_b},
        players_db=players_db,
        rostered_ids={"a1", "b1"},
        free_agent_ids=[],
        injured_out_keys_by_team={},
        live_week=9,
    )
    hist_df = pd.DataFrame([
        {"game_id": "h1", "game_date": "2026-12-10", "season": 2026, "player_id": "a1", "player_name": "Alpha Guard", "player_key": "alpha guard", "team": "NYK", "opponent": "MIA", "home": 1.0, "minutes": 32, "pts": 22, "reb": 4, "ast": 7, "stl": 1, "blk": 0, "fg3m": 2, "tov": 2, "fgm": 8, "fga": 17, "ftm": 4, "fta": 5, "pos_bucket": "G", "starter": 1, "vegas_total": 222.0, "team_spread": -3.0},
        {"game_id": "h2", "game_date": "2026-12-10", "season": 2026, "player_id": "b1", "player_name": "Beta Wing", "player_key": "beta wing", "team": "BOS", "opponent": "ORL", "home": 1.0, "minutes": 33, "pts": 20, "reb": 6, "ast": 4, "stl": 1, "blk": 1, "fg3m": 2, "tov": 2, "fgm": 7, "fga": 16, "ftm": 4, "fta": 5, "pos_bucket": "F", "starter": 1, "vegas_total": 220.0, "team_spread": -4.0},
    ])
    wk_sched = pd.DataFrame([
        {"game_id": "w9_1", "game_date": pd.Timestamp("2026-12-14"), "team": "NYK", "opponent": "HOU", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 221.0, "team_spread": 2.0},
        {"game_id": "w9_2", "game_date": pd.Timestamp("2026-12-16"), "team": "NYK", "opponent": "NOP", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 225.0, "team_spread": -4.0},
        {"game_id": "w9_3", "game_date": pd.Timestamp("2026-12-14"), "team": "BOS", "opponent": "WAS", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 223.0, "team_spread": -8.0},
        {"game_id": "w9_4", "game_date": pd.Timestamp("2026-12-17"), "team": "BOS", "opponent": "CLE", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 219.0, "team_spread": 1.0},
    ])

    mu = analyze_matchup(team_a, team_b, snap, hist_df, wk_sched, model, n_sims=2000, seed=42)
    assert 0.0 <= mu["win_prob"] <= 1.0
    assert len(mu["decisions"]) == 1
    assert mu["decisions"][0]["recommendation"] == "UPCOMING"
    assert mu["holistic_plans"] == []
    pa = mu["my"]["plans"]["a1"]
    assert pa.status == "UPCOMING"
    assert len(pa.remaining_games) == 2
    assert pa.ev_cutoff_next is not None and pa.ev_cutoff_next > 0.0


def test_refresh_clears_schedule_and_players_caches(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from fastapi.testclient import TestClient

    from sleeper_lockin.web import server

    sched_file = tmp_path / "sched_wk_9.parquet"
    players_file = tmp_path / "players_nba.json"
    sched_file.write_bytes(b"dummy")
    players_file.write_text("{}", encoding="utf-8")

    fake_cfg = SimpleNamespace(
        cache_dir=tmp_path,
        game_logs_25_26_path=tmp_path / "missing_25_26.parquet",
    )
    monkeypatch.setattr(server, "_get_cfg", lambda league_id=None, user=None: fake_cfg)
    monkeypatch.setattr(server, "run_fetch_data", lambda cfg, include_prev_season=True: {"2026-27": 10})

    client = TestClient(server.app)
    res = client.post("/api/refresh")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert not sched_file.exists()
    assert not players_file.exists()


def test_static_pages_export_creates_full_dashboard_bundle(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import json

    from sleeper_lockin.web import static_export

    fake_handlers = {
        "bootstrap": lambda league_id=None, week=None, user=None: {
            "league_id": league_id or "L1",
            "league_name": "Test League",
            "season": "2026",
            "week": 9,
            "live_week": 9,
            "week_start": "2026-12-14",
            "week_end": "2026-12-20",
            "selected_user": "jiraka",
        },
        "matchup": lambda req: {"week": 9, "win_prob": 0.52, "decisions": []},
        "league_matchups": lambda league_id=None, week=None, user=None: {"week": 9, "matchups": [], "leaderboard": []},
        "guide": lambda req: {"week": 9, "daily_slate": [], "player_cards": []},
        "waivers": lambda league_id=None, week=None, user=None: {"week": 9, "rows": []},
        "ros": lambda league_id=None, week=None, user=None: {"rows": [], "team_rosters": {}, "roster_positions": ["PG"], "replacement_ev": {"weekly": 20.0}},
        "rankings": lambda league_id=None, week=None, healthy_only=False: {"healthy_only": healthy_only, "rows": []},
        "history": lambda league_id=None, season="current", include_playoffs=False: {
            "seasons_available": ["2026", "2025"],
            "summary": [],
            "season": season,
            "include_playoffs": include_playoffs,
        },
        "draft": lambda league_id=None: {"summary": {"total_picks": 0}, "picks": []},
        "backtest": lambda: {"ready": True, "eval_season": "2025-26"},
    }
    monkeypatch.setattr(static_export, "create_app", lambda: SimpleNamespace(state=SimpleNamespace(handlers=fake_handlers)))

    cfg = SimpleNamespace(league_id="L1", username="jiraka", docs_dir=tmp_path / "docs")
    res = static_export.export_static_dashboard(cfg, week=9)
    out = res["docs_dir"]

    assert (out / ".nojekyll").exists()
    idx_text = (out / "index.html").read_text(encoding="utf-8")
    assert "window.LOCKIN_STATIC_MODE = true;" in idx_text
    assert "./static/app.js" in idx_text
    assert '"/static/' not in idx_text

    for asset in ("styles.css", "tables.js", "charts.js", "app.js"):
        assert (out / "static" / asset).exists()

    expected_data = [
        "bootstrap.json",
        "matchup.json",
        "league_matchups.json",
        "guide.json",
        "waivers.json",
        "ros.json",
        "rankings_adj.json",
        "rankings_healthy.json",
        "history_current_reg.json",
        "history_current_po.json",
        "history_all_reg.json",
        "history_all_po.json",
        "history_2025_reg.json",
        "history_2025_po.json",
        "draft.json",
        "backtest.json",
        "manifest.json",
    ]
    for fname in expected_data:
        assert (out / "data" / fname).exists(), f"Missing {fname}"

    manifest = json.loads((out / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["week"] == 9
    assert "2025_reg" in manifest["history_keys"]
    assert "2025_po" in manifest["history_keys"]


def test_optimal_slot_sharing_staggered_tipoffs_and_slot_closing_cost():
    from sleeper_lockin.engine.lockin_dp import (
        PlayerWeekPlan,
        build_slot_sharing_context,
        simulate_optimal_slot_sharing,
    )

    n_sims = 600
    # 1 open PG slot, 2 PG players: early (16:00 PT = 00:00Z) and late (18:30 PT = 02:30Z)
    # Staggered-tipoff slot sharing lets you start early_pg and swap to late_pg if early_pg underperforms!
    plans = {
        "early_pg": PlayerWeekPlan(
            "early_pg", "Early PG", "early pg", "BOS", ("PG",), None, "PG", "UPCOMING", 0.0,
            [{"game_id": "g1", "date": "2026-12-16", "tipoff_utc": "2026-12-17T00:00:00Z", "mu": 20.0, "down_sd": 7.0, "up_sd": 7.0}],
            20.0, None, None, None, None, None, "UPCOMING", np.full(n_sims, 20.0),
        ),
        "late_pg": PlayerWeekPlan(
            "late_pg", "Late PG", "late pg", "LAL", ("PG",), None, "BN", "UPCOMING", 0.0,
            [{"game_id": "g2", "date": "2026-12-16", "tipoff_utc": "2026-12-17T02:30:00Z", "mu": 19.5, "down_sd": 7.0, "up_sd": 7.0}],
            19.5, None, None, None, None, None, "UPCOMING", np.full(n_sims, 19.5),
        ),
        "big_star": PlayerWeekPlan(
            "big_star", "Big Star", "big star", "NYK", ("C",), None, "BN", "UPCOMING", 0.0,
            [{"game_id": "g3", "date": "2026-12-16", "tipoff_utc": "2026-12-17T00:00:00Z", "mu": 28.0, "down_sd": 7.0, "up_sd": 7.0}],
            28.0, None, None, None, None, None, "UPCOMING", np.full(n_sims, 28.0),
        ),
    }
    ctx = build_slot_sharing_context(plans, game_shock_map=None, n_sims=n_sims, seed=123)
    assert ctx is not None

    # Staggered swap in 1 PG slot must beat single-player EV (20.0) because late_pg rescues duds
    shared_pg = simulate_optimal_slot_sharing(ctx, ["PG"], 0.0, set())
    assert shared_pg is not None
    assert float(np.mean(shared_pg)) > 21.5

    # Closing UTIL vs closing PG when big_star (C-only) needs UTIL: keeping UTIL open is strictly better
    lock_pg_open_util = simulate_optimal_slot_sharing(ctx, ["UTIL"], 25.0, {"early_pg"})
    lock_util_open_pg = simulate_optimal_slot_sharing(ctx, ["PG"], 25.0, {"early_pg"})
    assert lock_pg_open_util is not None and lock_util_open_pg is not None
    assert float(np.mean(lock_pg_open_util)) > float(np.mean(lock_util_open_pg)) + 5.0

    # Starter-to-starter slot shuffling:
    # Slots ['SG', 'SF']. At 16:00, wing (SG/SF, mu=22) starts in SG, sf_dud (SF, mu=12) starts in SF.
    # At 18:30, bench_sg (SG, mu=21) tips off: even if wing is kept, wing slides SG->SF to replace sf_dud!
    plans_shuf = {
        "wing": PlayerWeekPlan(
            "wing", "Wing Flex", "wing flex", "BOS", ("SG", "SF"), None, "SG", "UPCOMING", 0.0,
            [{"game_id": "s1", "date": "2026-12-16", "tipoff_utc": "2026-12-17T00:00:00Z", "mu": 22.0, "down_sd": 4.0, "up_sd": 4.0}],
            22.0, None, None, None, None, None, "UPCOMING", np.full(n_sims, 22.0),
        ),
        "sf_dud": PlayerWeekPlan(
            "sf_dud", "SF Dud", "sf dud", "ORL", ("SF",), None, "SF", "UPCOMING", 0.0,
            [{"game_id": "s2", "date": "2026-12-16", "tipoff_utc": "2026-12-17T00:00:00Z", "mu": 12.0, "down_sd": 4.0, "up_sd": 4.0}],
            12.0, None, None, None, None, None, "UPCOMING", np.full(n_sims, 12.0),
        ),
        "bench_sg": PlayerWeekPlan(
            "bench_sg", "Bench SG", "bench sg", "LAL", ("SG",), None, "BN", "UPCOMING", 0.0,
            [{"game_id": "s3", "date": "2026-12-16", "tipoff_utc": "2026-12-17T02:30:00Z", "mu": 21.0, "down_sd": 4.0, "up_sd": 4.0}],
            21.0, None, None, None, None, None, "UPCOMING", np.full(n_sims, 21.0),
        ),
    }
    ctx_shuf = build_slot_sharing_context(plans_shuf, game_shock_map=None, n_sims=n_sims, seed=456)
    assert ctx_shuf is not None
    shuf_res = simulate_optimal_slot_sharing(ctx_shuf, ["SG", "SF"], 0.0, set())
    assert shuf_res is not None
    # Static best without shuffling would be 22 + 12 = 34; with wing sliding SG->SF + bench_sg in SG -> ~43+
    assert float(np.mean(shuf_res)) > 40.0


def test_lock_state_store_earlier_game_score_and_label_persistence(tmp_path):
    from sleeper_lockin.lock_store import LockStateStore

    store = LockStateStore(tmp_path / "locks.json")
    store.set_player_lock("L1", "2026", 9, 2, "2179", True, slot="SG", score=28.0, game_label="12/14 @ UTA")

    entries = store.get_week_lock_entries("L1", "2026", 9)["2"]["2179"]
    assert entries["locked"] is True
    assert entries["slot"] == "SG"
    assert entries["score"] == 28.0
    assert entries["game_label"] == "12/14 @ UTA"
    assert store.get_roster_locked_scores("L1", "2026", 9, 2) == {"2179": 28.0}
    assert store.get_roster_locked_game_labels("L1", "2026", 9, 2) == {"2179": "12/14 @ UTA"}

    # Switching back to Latest/Auto score (score=None, game_label=None) keeps lock & slot cleanly
    store.set_player_lock("L1", "2026", 9, 2, "2179", True, slot="SG", score=None, game_label=None)
    assert store.get_roster_locked_scores("L1", "2026", 9, 2) == {}
    assert store.get_roster_locked_slots("L1", "2026", 9, 2) == {"2179": "SG"}

    # Unlocking removes all score/label metadata
    store.set_player_lock("L1", "2026", 9, 2, "2179", False)
    entries_off = store.get_week_lock_entries("L1", "2026", 9)["2"]["2179"]
    assert entries_off["locked"] is False
    assert entries_off.get("score") is None
    assert entries_off.get("game_label") is None


def test_earlier_game_locked_score_override_in_dp_and_matchup():
    import pytest

    from sleeper_lockin.config import load_config
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.engine.lockin_dp import analyze_matchup, analyze_team_week
    from sleeper_lockin.model import LockInHybridModel

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    players_db = {
        "melo": PlayerInfo("melo", "LaMelo Ball", "lamelo ball", "MIN", ("PG", "SG"), None, "ACT"),
        "opp1": PlayerInfo("opp1", "Opp Guard", "opp guard", "LAL", ("PG", "SG"), None, "ACT"),
    }
    team_a = TeamState(2, "u2", "jiraka", 5, 3, 0, 1200.0, 1100.0, ["melo"], ["melo"], [], {"melo": 35.5}, 1, 35.5)
    team_b = TeamState(4, "u4", "opp", 6, 2, 0, 1250.0, 1120.0, ["opp1"], ["opp1"], [], {"opp1": 20.0}, 1, 20.0)
    snap = LeagueSnapshot(
        league_id="L1",
        league_name="Test",
        season="2026",
        week=9,
        season_start_date="2026-10-20",
        playoff_week_start=22,
        playoff_teams=6,
        num_teams=2,
        roster_positions=["PG", "UTIL", "BN"],
        scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
        teams={2: team_a, 4: team_b},
        players_db=players_db,
        rostered_ids={"melo", "opp1"},
        free_agent_ids=[],
        injured_out_keys_by_team={},
        live_week=9,
    )
    # Chronological Week 9 games: 12/14 @ UTA = 28.0 FPTS, 12/16 vs LAL = 35.5 FPTS
    hist_df = pd.DataFrame([
        {"game_id": "g1", "game_date": "2026-12-14", "season": 2026, "player_id": "melo", "player_name": "LaMelo Ball", "player_key": "lamelo ball", "team": "MIN", "opponent": "UTA", "home": 0.0, "minutes": 30, "pts": 29, "reb": 4, "ast": 7, "stl": 0, "blk": 0, "fg3m": 7, "tov": 1, "fgm": 10, "fga": 20, "ftm": 2, "fta": 2, "pos_bucket": "G", "starter": 1, "vegas_total": 225.0, "team_spread": -3.0},
        {"game_id": "g2", "game_date": "2026-12-16", "season": 2026, "player_id": "melo", "player_name": "LaMelo Ball", "player_key": "lamelo ball", "team": "MIN", "opponent": "LAL", "home": 1.0, "minutes": 39, "pts": 22, "reb": 5, "ast": 17, "stl": 1, "blk": 0, "fg3m": 5, "tov": 3, "fgm": 8, "fga": 18, "ftm": 1, "fta": 2, "pos_bucket": "G", "starter": 1, "vegas_total": 224.0, "team_spread": -2.0},
        {"game_id": "g3", "game_date": "2026-12-14", "season": 2026, "player_id": "opp1", "player_name": "Opp Guard", "player_key": "opp guard", "team": "LAL", "opponent": "PHX", "home": 1.0, "minutes": 30, "pts": 20, "reb": 4, "ast": 5, "stl": 1, "blk": 0, "fg3m": 2, "tov": 2, "fgm": 7, "fga": 15, "ftm": 4, "fta": 4, "pos_bucket": "G", "starter": 1, "vegas_total": 220.0, "team_spread": -1.0},
    ])
    wk_sched = pd.DataFrame([
        {"game_id": "g1", "game_date": pd.Timestamp("2026-12-14"), "team": "MIN", "opponent": "UTA", "home": 0.0, "completed": True, "is_nba_cup": False, "vegas_total": 225.0, "team_spread": -3.0},
        {"game_id": "g2", "game_date": pd.Timestamp("2026-12-16"), "team": "MIN", "opponent": "LAL", "home": 1.0, "completed": True, "is_nba_cup": False, "vegas_total": 224.0, "team_spread": -2.0},
        {"game_id": "g4", "game_date": pd.Timestamp("2026-12-18"), "team": "MIN", "opponent": "LAL", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 226.0, "team_spread": -2.0},
        {"game_id": "g3", "game_date": pd.Timestamp("2026-12-14"), "team": "LAL", "opponent": "PHX", "home": 1.0, "completed": True, "is_nba_cup": False, "vegas_total": 220.0, "team_spread": -1.0},
        {"game_id": "g5", "game_date": pd.Timestamp("2026-12-18"), "team": "LAL", "opponent": "MIN", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 226.0, "team_spread": 2.0},
    ])

    tw = analyze_team_week(
        team_a,
        snap,
        hist_df,
        wk_sched,
        model,
        locked_overrides={"melo": True},
        locked_scores={"melo": 28.0},
        n_sims=1000,
        seed=42,
    )
    pm = tw["plans"]["melo"]
    assert pm.status == "LOCKED_USER"
    assert pm.sleeper_score == 28.0
    assert pm.ev_total == 28.0
    assert np.allclose(pm.draws, 28.0)
    assert [(g["label"], g["fpts"]) for g in pm.played_games] == [("12/14 @ UTA", 28.0), ("12/16 vs LAL", 35.5)]

    mu = analyze_matchup(
        team_a,
        team_b,
        snap,
        hist_df,
        wk_sched,
        model,
        locked_overrides={"melo": True},
        locked_scores={"melo": 28.0},
        n_sims=1000,
        seed=42,
    )
    assert np.isclose(mu["my"]["mean"], 28.0)


def test_api_put_earlier_game_lock_updates_matchup_row(monkeypatch, tmp_path):
    import pytest
    from fastapi.testclient import TestClient

    from sleeper_lockin.config import load_config
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.lock_store import LockStateStore
    from sleeper_lockin.model import LockInHybridModel
    from sleeper_lockin.web import server

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    store = LockStateStore(tmp_path / "lock_states_api.json")
    players_db = {
        "melo": PlayerInfo("melo", "LaMelo Ball", "lamelo ball", "MIN", ("PG", "SG"), None, "ACT"),
        "opp1": PlayerInfo("opp1", "Opp Guard", "opp guard", "LAL", ("PG", "SG"), None, "ACT"),
    }
    team_a = TeamState(2, "u2", "jiraka", 5, 3, 0, 1200.0, 1100.0, ["melo"], ["melo"], [], {"melo": 35.5}, 1, 35.5)
    team_b = TeamState(4, "u4", "opp", 6, 2, 0, 1250.0, 1120.0, ["opp1"], ["opp1"], [], {"opp1": 20.0}, 1, 20.0)
    snap = LeagueSnapshot(
        league_id="L_EARLY",
        league_name="Test League",
        season="2026",
        week=9,
        season_start_date="2026-10-20",
        playoff_week_start=22,
        playoff_teams=6,
        num_teams=2,
        roster_positions=["PG", "UTIL", "BN"],
        scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
        teams={2: team_a, 4: team_b},
        players_db=players_db,
        rostered_ids={"melo", "opp1"},
        free_agent_ids=[],
        injured_out_keys_by_team={},
        live_week=9,
    )
    hist_df = pd.DataFrame([
        {"game_id": "g1", "game_date": "2026-12-14", "season": 2026, "player_id": "melo", "player_name": "LaMelo Ball", "player_key": "lamelo ball", "team": "MIN", "opponent": "UTA", "home": 0.0, "minutes": 30, "pts": 29, "reb": 4, "ast": 7, "stl": 0, "blk": 0, "fg3m": 7, "tov": 1, "fgm": 10, "fga": 20, "ftm": 2, "fta": 2, "pos_bucket": "G", "starter": 1, "vegas_total": 225.0, "team_spread": -3.0},
        {"game_id": "g2", "game_date": "2026-12-16", "season": 2026, "player_id": "melo", "player_name": "LaMelo Ball", "player_key": "lamelo ball", "team": "MIN", "opponent": "LAL", "home": 1.0, "minutes": 39, "pts": 22, "reb": 5, "ast": 17, "stl": 1, "blk": 0, "fg3m": 5, "tov": 3, "fgm": 8, "fga": 18, "ftm": 1, "fta": 2, "pos_bucket": "G", "starter": 1, "vegas_total": 224.0, "team_spread": -2.0},
    ])
    wk_sched = pd.DataFrame([
        {"game_id": "g1", "game_date": pd.Timestamp("2026-12-14"), "team": "MIN", "opponent": "UTA", "home": 0.0, "completed": True, "is_nba_cup": False, "vegas_total": 225.0, "team_spread": -3.0},
        {"game_id": "g2", "game_date": pd.Timestamp("2026-12-16"), "team": "MIN", "opponent": "LAL", "home": 1.0, "completed": True, "is_nba_cup": False, "vegas_total": 224.0, "team_spread": -2.0},
        {"game_id": "g4", "game_date": pd.Timestamp("2026-12-18"), "team": "MIN", "opponent": "LAL", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 226.0, "team_spread": -2.0},
        {"game_id": "g5", "game_date": pd.Timestamp("2026-12-18"), "team": "LAL", "opponent": "MIN", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 226.0, "team_spread": 2.0},
    ])
    monkeypatch.setattr(server, "_get_lock_store", lambda c: store)
    monkeypatch.setattr(server, "_load_snapshot_bundles", lambda c, w: (snap, wk_sched, pd.DataFrame(), pd.DataFrame(), "2027-03-15", "2027-04-04"))
    monkeypatch.setattr(server, "_load_model_cached", lambda c: model)
    monkeypatch.setattr(server, "_load_logs_cached", lambda c: hist_df)

    client = TestClient(server.app)
    r_put = client.put(
        "/api/locks",
        json={
            "league_id": "L_EARLY",
            "week": 9,
            "roster_id": 2,
            "player_id": "melo",
            "locked": True,
            "slot": "PG",
            "score": 28.0,
            "game_label": "12/14 @ UTA",
        },
    )
    assert r_put.status_code == 200
    assert r_put.json()["lock_entries_by_roster"]["2"]["melo"]["score"] == 28.0

    r_mu = client.post("/api/matchup", json={"league_id": "L_EARLY", "week": 9, "user": "jiraka"})
    assert r_mu.status_code == 200
    m = r_mu.json()
    row = m["my_lock_rows"][0]
    assert row["locked"] is True
    assert row["current_score"] == 28.0
    assert row["ev_total"] == 28.0
    assert row["locked_score"] == 28.0
    assert row["locked_game_label"] == "12/14 @ UTA"
    assert row["lock_game_value"] == "28.0|12/14 @ UTA"
    assert row["lock_game_auto_label"] == "Latest (35.5)"
    assert [o["label"] for o in row["game_options"]] == ["12/14 @ UTA (28.0)", "12/16 vs LAL (35.5)", "Custom FPTS..."]


def test_api_matchup_simulate_calculates_deltas_without_saving_locks(monkeypatch, tmp_path):
    import pytest
    from fastapi.testclient import TestClient

    from sleeper_lockin.config import load_config
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.lock_store import LockStateStore
    from sleeper_lockin.model import LockInHybridModel
    from sleeper_lockin.web import server

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    store = LockStateStore(tmp_path / "lock_states_sim.json")
    players_db = {
        "melo": PlayerInfo("melo", "LaMelo Ball", "lamelo ball", "MIN", ("PG", "SG"), None, "ACT"),
        "opp1": PlayerInfo("opp1", "Opp Guard", "opp guard", "LAL", ("PG", "SG"), None, "ACT"),
    }
    team_a = TeamState(2, "u2", "jiraka", 5, 3, 0, 1200.0, 1100.0, ["melo"], ["melo"], [], {"melo": 35.5}, 1, 35.5)
    team_b = TeamState(4, "u4", "opp", 6, 2, 0, 1250.0, 1120.0, ["opp1"], ["opp1"], [], {"opp1": 22.0}, 1, 22.0)
    snap = LeagueSnapshot(
        league_id="L_SIM",
        league_name="Sim League",
        season="2026",
        week=9,
        season_start_date="2026-10-20",
        playoff_week_start=22,
        playoff_teams=6,
        num_teams=2,
        roster_positions=["PG", "UTIL", "BN"],
        scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
        teams={2: team_a, 4: team_b},
        players_db=players_db,
        rostered_ids={"melo", "opp1"},
        free_agent_ids=[],
        injured_out_keys_by_team={},
        live_week=9,
    )
    hist_df = pd.DataFrame([
        {"game_id": "g1", "game_date": "2026-12-14", "season": 2026, "player_id": "melo", "player_name": "LaMelo Ball", "player_key": "lamelo ball", "team": "MIN", "opponent": "UTA", "home": 0.0, "minutes": 30, "pts": 29, "reb": 4, "ast": 7, "stl": 0, "blk": 0, "fg3m": 7, "tov": 1, "fgm": 10, "fga": 20, "ftm": 2, "fta": 2, "pos_bucket": "G", "starter": 1, "vegas_total": 225.0, "team_spread": -3.0},
        {"game_id": "g2", "game_date": "2026-12-16", "season": 2026, "player_id": "melo", "player_name": "LaMelo Ball", "player_key": "lamelo ball", "team": "MIN", "opponent": "LAL", "home": 1.0, "minutes": 39, "pts": 22, "reb": 5, "ast": 17, "stl": 1, "blk": 0, "fg3m": 5, "tov": 3, "fgm": 8, "fga": 18, "ftm": 1, "fta": 2, "pos_bucket": "G", "starter": 1, "vegas_total": 224.0, "team_spread": -2.0},
        {"game_id": "go1", "game_date": "2026-12-14", "season": 2026, "player_id": "opp1", "player_name": "Opp Guard", "player_key": "opp guard", "team": "LAL", "opponent": "MIN", "home": 1.0, "minutes": 31, "pts": 18, "reb": 4, "ast": 6, "stl": 1, "blk": 0, "fg3m": 2, "tov": 2, "fgm": 7, "fga": 15, "ftm": 2, "fta": 2, "pos_bucket": "G", "starter": 1, "vegas_total": 224.0, "team_spread": 2.0},
    ])
    wk_sched = pd.DataFrame([
        {"game_id": "g1", "game_date": pd.Timestamp("2026-12-14"), "team": "MIN", "opponent": "UTA", "home": 0.0, "completed": True, "is_nba_cup": False, "vegas_total": 225.0, "team_spread": -3.0},
        {"game_id": "g2", "game_date": pd.Timestamp("2026-12-16"), "team": "MIN", "opponent": "LAL", "home": 1.0, "completed": True, "is_nba_cup": False, "vegas_total": 224.0, "team_spread": -2.0},
        {"game_id": "g4", "game_date": pd.Timestamp("2026-12-18"), "team": "MIN", "opponent": "LAL", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 226.0, "team_spread": -2.0},
        {"game_id": "g5", "game_date": pd.Timestamp("2026-12-18"), "team": "LAL", "opponent": "MIN", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 226.0, "team_spread": 2.0},
    ])
    monkeypatch.setattr(server, "_get_lock_store", lambda c: store)
    monkeypatch.setattr(server, "_load_snapshot_bundles", lambda c, w: (snap, wk_sched, pd.DataFrame(), pd.DataFrame(), "2027-03-15", "2027-04-04"))
    monkeypatch.setattr(server, "_load_model_cached", lambda c: model)
    monkeypatch.setattr(server, "_load_logs_cached", lambda c: hist_df)

    client = TestClient(server.app)
    assert store.get_week_locks("L_SIM", "2026", 9) == {}

    r_base = client.post("/api/matchup", json={"league_id": "L_SIM", "week": 9, "user": "jiraka"})
    assert r_base.status_code == 200
    base = r_base.json()
    assert base["is_simulated"] is False
    assert base["simulation_delta"] is None

    # Simulate locking both my player (with slot + earlier-game score + label) and opponent player
    r_sim = client.post(
        "/api/matchup",
        json={
            "league_id": "L_SIM",
            "week": 9,
            "user": "jiraka",
            "simulate": True,
            "locked_overrides": {"melo": True},
            "locked_slots": {"melo": "PG"},
            "locked_scores": {"melo": 28.0},
            "locked_game_labels": {"melo": "12/14 @ UTA"},
            "opp_locked_overrides": {"opp1": True},
            "opp_locked_slots": {"opp1": "PG"},
        },
    )
    assert r_sim.status_code == 200
    sim = r_sim.json()
    assert sim["is_simulated"] is True
    assert sim["my_saved_locks"] == {}
    assert sim["opp_saved_locks"] == {}
    assert sim["my_sim_locks"] == {"melo": True}
    assert sim["opp_sim_locks"] == {"opp1": True}
    assert store.get_week_locks("L_SIM", "2026", 9) == {}

    sd = sim["simulation_delta"]
    assert sd["has_changes"] is True
    assert sd["n_changes"] == 2
    assert sd["n_my_changes"] == 1
    assert sd["n_opp_changes"] == 1
    assert round(sd["my_ev_after"] - sd["my_ev_before"], 1) == sd["my_ev_delta"]
    assert round(sd["my_sd_after"] - sd["my_sd_before"], 1) == sd["my_sd_delta"]
    assert round(sd["my_p10_after"] - sd["my_p10_before"], 1) == sd["my_p10_delta"]
    assert round(sd["my_p90_after"] - sd["my_p90_before"], 1) == sd["my_p90_delta"]
    assert round(sd["opp_ev_after"] - sd["opp_ev_before"], 1) == sd["opp_ev_delta"]
    assert round(sd["margin_after"] - sd["margin_before"], 1) == sd["margin_delta"]
    assert round(sd["margin_sd_after"] - sd["margin_sd_before"], 1) == sd["margin_sd_delta"]
    assert sd["my_ev_after"] == 28.0
    assert sd["opp_ev_after"] == 22.0
    assert round((sd["win_prob_after"] - sd["win_prob_before"]) * 100.0, 1) == sd["win_prob_delta_pct"]

    my_row = sim["my_lock_rows"][0]
    assert my_row["lock_source"] == "SIM"
    assert my_row["sim_modified"] is True
    assert my_row["sim_action"] == "lock"
    assert my_row["locked_score"] == 28.0
    assert my_row["locked_game_label"] == "12/14 @ UTA"
    assert my_row["ev_total"] == 28.0
    opp_row = sim["opp_lock_rows"][0]
    assert opp_row["lock_source"] == "SIM"
    assert opp_row["sim_modified"] is True
    assert opp_row["sim_action"] == "lock"

    # Now persist a real lock on disk, then simulate unlocking it without modifying disk
    store.set_player_lock("L_SIM", "2026", 9, 2, "melo", True, slot="PG", score=28.0, game_label="12/14 @ UTA")
    r_unlock = client.post(
        "/api/matchup",
        json={
            "league_id": "L_SIM",
            "week": 9,
            "user": "jiraka",
            "simulate": True,
            "locked_overrides": {},
            "locked_slots": {},
            "locked_scores": {},
            "locked_game_labels": {},
        },
    )
    assert r_unlock.status_code == 200
    un = r_unlock.json()
    assert un["is_simulated"] is True
    assert un["my_saved_locks"] == {"melo": True}
    u_row = un["my_lock_rows"][0]
    assert u_row["lock_source"] == "SIM UNLOCK"
    assert u_row["sim_modified"] is True
    assert u_row["sim_action"] == "unlock"
    assert store.get_roster_locks("L_SIM", "2026", 9, 2) == {"melo": True}


def test_sleeper_week_player_stats_applies_flagrant_technical_and_bonuses(monkeypatch, tmp_path):
    from sleeper_lockin.data.sleeper import SleeperClient

    raw_rows = [
        {
            "player_id": "2179",
            "date": "2026-12-14",
            "team": "MIN",
            "opponent": "UTA",
            "game_id": "sl_g1",
            "stats": {"min": 30.0, "pts": 29.0, "reb": 4.0, "ast": 7.0, "tpm": 7.0, "to": 1.0, "ff": 1.0},
        },
        {
            "player_id": "2179",
            "date": "2026-12-16",
            "team": "MIN",
            "opponent": "LAL",
            "game_id": "sl_g2",
            "stats": {"min": 39.3, "pts": 22.0, "reb": 5.0, "ast": 17.0, "stl": 1.0, "tpm": 5.0, "to": 3.0, "dd": 1.0},
        },
        {
            "player_id": "1803",
            "date": "2026-12-14",
            "team": "NYK",
            "opponent": "HOU",
            "game_id": "sl_g3",
            "stats": {"min": 32.0, "pts": 16.0, "reb": 6.0, "ast": 5.0, "to": 0.0, "tf": 1.0},
        },
        # DNP row (min=0) should be skipped
        {
            "player_id": "9999",
            "date": "2026-12-14",
            "team": "NYK",
            "opponent": "HOU",
            "game_id": "sl_g4",
            "stats": {"min": 0.0, "pts": 0.0},
        },
    ]
    client = SleeperClient(cache_dir=tmp_path)
    monkeypatch.setattr(client, "_get_json", lambda path, retries=3, base_url="": raw_rows)

    res = client.get_week_player_stats("2026", 9)
    assert [g["fpts"] for g in res["2179"]] == [26.0, 35.5]
    assert res["2179"][0]["ff"] == 1.0
    assert res["1803"][0]["fpts"] == 17.0
    assert res["1803"][0]["tf"] == 1.0
    assert "9999" not in res


def test_espn_boxscore_extracts_flagrant_and_technical_fouls(monkeypatch):
    from sleeper_lockin.data import espn
    from sleeper_lockin.utils import calc_fpts_vec

    fake_summary = {
        "plays": [
            {"type": {"text": "Flagrant Foul Type 1"}, "text": "LaMelo Ball flagrant foul type 1", "participants": [{"athlete": {"id": "4432816"}}]},
            {"type": {"text": "Free Throw - Flagrant 1 of 2"}, "text": "Opponent makes free throw flagrant 1 of 2", "participants": [{"athlete": {"id": "4432816"}}]},
            {"type": {"text": "Technical Foul"}, "text": "Josh Hart technical foul", "participants": [{"athlete": {"id": "3062679"}}]},
            {"type": {"text": "Technical Foul - Defensive 3-Seconds"}, "text": "Defensive 3-seconds technical", "participants": [{"athlete": {"id": "3062679"}}]},
            {"type": {"text": "Coach Technical Foul"}, "text": "Coach technical foul", "participants": [{"athlete": {"id": "3062679"}}]},
        ],
        "boxscore": {
            "players": [
                {
                    "team": {"abbreviation": "MIN"},
                    "statistics": [
                        {
                            "labels": ["MIN", "FG", "3PT", "FT", "REB", "AST", "STL", "BLK", "TO", "PTS"],
                            "athletes": [
                                {
                                    "starter": True,
                                    "athlete": {"id": "4432816", "displayName": "LaMelo Ball", "position": {"abbreviation": "PG"}},
                                    "stats": ["30", "10-20", "7-12", "2-2", "4", "7", "0", "0", "1", "29"],
                                }
                            ],
                        }
                    ],
                },
                {
                    "team": {"abbreviation": "NYK"},
                    "statistics": [
                        {
                            "labels": ["MIN", "FG", "3PT", "FT", "REB", "AST", "STL", "BLK", "TO", "PTS"],
                            "athletes": [
                                {
                                    "starter": True,
                                    "athlete": {"id": "3062679", "displayName": "Josh Hart", "position": {"abbreviation": "SF"}},
                                    "stats": ["32", "6-11", "0-2", "4-4", "6", "5", "0", "0", "0", "16"],
                                }
                            ],
                        }
                    ],
                },
            ]
        },
    }
    monkeypatch.setattr(espn, "_get_json", lambda url, retries=3: fake_summary)
    rows = espn.fetch_game_boxscore({"game_id": "g1", "game_date": "2026-12-14", "home_team": "UTA", "away_team": "MIN", "vegas_total": 225.0, "home_spread": 3.0}, 2026)
    df = pd.DataFrame(rows)
    df["fpts"] = calc_fpts_vec(df)
    melo_row = df[df["player_id"] == "4432816"].iloc[0]
    hart_row = df[df["player_id"] == "3062679"].iloc[0]
    assert melo_row["ff"] == 1.0 and melo_row["tf"] == 0.0 and melo_row["fpts"] == 26.0
    assert hart_row["ff"] == 0.0 and hart_row["tf"] == 1.0 and hart_row["fpts"] == 17.0


def test_sleeper_same_day_lag_upgrades_score_while_prior_day_detects_lock():
    import pytest

    from sleeper_lockin.config import load_config
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.engine.lockin_dp import analyze_team_week
    from sleeper_lockin.model import LockInHybridModel

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    nba_today = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=11)).tz_localize(None).normalize()
    g1_str = (nba_today - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    g2_today_str = nba_today.strftime("%Y-%m-%d")
    g3_fut_str = (nba_today + pd.Timedelta(days=2)).strftime("%Y-%m-%d")

    players_db = {
        "4883": PlayerInfo("4883", "Brayden Burries", "brayden burries", "MIL", ("PG", "SG"), None, "ACT"),
    }
    team = TeamState(2, "u2", "jiraka", 5, 3, 0, 1200.0, 1100.0, ["4883"], ["4883"], [], {"4883": 21.0}, 1, 21.0)
    hist_df = pd.DataFrame([
        {"game_id": "h0", "game_date": "2026-12-01", "season": 2026, "player_id": "4883", "player_name": "Brayden Burries", "player_key": "brayden burries", "team": "MIL", "opponent": "CHI", "home": 1.0, "minutes": 25, "pts": 18, "reb": 4, "ast": 4, "stl": 1, "blk": 0, "fg3m": 2, "tov": 1, "fgm": 7, "fga": 14, "ftm": 2, "fta": 2, "pos_bucket": "G", "starter": 1, "vegas_total": 220.0, "team_spread": -3.0},
    ])
    wk_sched = pd.DataFrame([
        {"game_id": "e1", "game_date": pd.Timestamp(g1_str), "team": "MIL", "opponent": "DAL", "home": 0.0, "completed": True, "is_nba_cup": False, "vegas_total": 222.0, "team_spread": 2.0},
        {"game_id": "e2", "game_date": pd.Timestamp(g2_today_str), "team": "MIL", "opponent": "HOU", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 221.0, "team_spread": 4.0},
        {"game_id": "e3", "game_date": pd.Timestamp(g3_fut_str), "team": "MIL", "opponent": "PHX", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 224.0, "team_spread": -2.0},
    ])
    snap_today = LeagueSnapshot(
        league_id="L1",
        league_name="Test",
        season="2026",
        week=9,
        season_start_date="2026-10-20",
        playoff_week_start=22,
        playoff_teams=6,
        num_teams=2,
        roster_positions=["SG", "BN"],
        scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5, "ff": -2.0, "tf": -2.0},
        teams={2: team},
        players_db=players_db,
        rostered_ids={"4883"},
        free_agent_ids=[],
        injured_out_keys_by_team={},
        live_week=9,
        week_player_games={
            "4883": [
                {"game_id": "s1", "date": g1_str, "team": "MIL", "opponent": "DAL", "fpts": 21.0, "ff": 0.0, "tf": 0.0},
                {"game_id": "s2", "date": g2_today_str, "team": "MIL", "opponent": "HOU", "fpts": 23.5, "ff": 0.0, "tf": 0.0},
            ]
        },
    )

    # 1. Active NBA day lag: /matchups still reports 21.0 while today's 23.5 is in week_player_games -> PLAYED_OPEN @ 23.5
    res_today = analyze_team_week(team, snap_today, hist_df, wk_sched, model, n_sims=1000, seed=42)
    p = res_today["plans"]["4883"]
    assert p.status == "PLAYED_OPEN"
    assert p.sleeper_score == 23.5
    assert [(g["label"], g["fpts"]) for g in p.played_games] == [
        (f"{pd.Timestamp(g1_str).strftime('%m/%d')} @ DAL", 21.0),
        (f"{pd.Timestamp(g2_today_str).strftime('%m/%d')} @ HOU", 23.5),
    ]
    assert [g["game_id"] for g in p.remaining_games] == ["e3"]

    # 2. Prior NBA day: g2 was yesterday (< nba_today) while /matchups still shows 21.0 -> LOCKED_EARLIER @ 21.0
    g2_yest_str = (nba_today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    snap_past = LeagueSnapshot(
        **{
            **snap_today.__dict__,
            "week_player_games": {
                "4883": [
                    {"game_id": "s1", "date": g1_str, "team": "MIL", "opponent": "DAL", "fpts": 21.0, "ff": 0.0, "tf": 0.0},
                    {"game_id": "s2", "date": g2_yest_str, "team": "MIL", "opponent": "HOU", "fpts": 23.5, "ff": 0.0, "tf": 0.0},
                ]
            },
        }
    )
    wk_sched_past = wk_sched.copy()
    wk_sched_past.loc[wk_sched_past["game_id"] == "e2", "game_date"] = pd.Timestamp(g2_yest_str)
    wk_sched_past.loc[wk_sched_past["game_id"] == "e2", "completed"] = True
    res_past = analyze_team_week(team, snap_past, hist_df, wk_sched_past, model, n_sims=1000, seed=42)
    assert res_past["plans"]["4883"].status == "LOCKED_EARLIER"
    assert res_past["plans"]["4883"].sleeper_score == 21.0


def test_holistic_slot_demand_prefers_center_over_pf():
    from sleeper_lockin.engine.lockin_dp import _assign_tightest_collision_free_slots

    def _mk_plan(pid: str, name: str, pos: tuple[str, ...], score: float = 0.0, ev: float = 25.0) -> PlayerWeekPlan:
        return PlayerWeekPlan(
            player_id=pid,
            player_name=name,
            player_key=name.lower(),
            team="NBA",
            positions=pos,
            injury_status=None,
            slot=pos[0],
            status="PLAYED_OPEN" if score > 0 else "UPCOMING",
            sleeper_score=score,
            remaining_games=[],
            ev_total=ev,
            ev_cutoff_next=None,
            win_opt_cutoff=None,
            p_win_lock=None,
            p_win_pass=None,
            win_prob_delta=None,
            recommendation="LOCK",
            draws=np.full(50, ev, dtype=float),
        )

    plans = {
        "mara": _mk_plan("mara", "Aday Mara", ("PF", "C"), score=32.0, ev=32.0),
        "pf1": _mk_plan("pf1", "Forward One", ("SF", "PF")),
        "pf2": _mk_plan("pf2", "Forward Two", ("PF",)),
        "pf3": _mk_plan("pf3", "Forward Three", ("SF", "PF")),
        "c1": _mk_plan("c1", "Center One", ("C",)),
    }
    avail = ["PG", "SG", "G", "SF", "PF", "F", "C", "UTIL", "UTIL"]
    chosen, rem = _assign_tightest_collision_free_slots(
        ["mara"],
        avail,
        plans,
        remaining_pids=["pf1", "pf2", "pf3", "c1"],
    )
    assert chosen == [("C", "mara")]
    assert "PF" in rem and "C" not in rem


def test_trajectory_honors_earlier_lock_and_other_players():
    from sleeper_lockin.engine.lockin_dp import compute_weekly_win_trajectory

    def _mk_plan(
        pid: str,
        name: str,
        slot: str,
        status: str,
        score: float,
        played: list[dict],
        rem: list[dict],
        ev: float = 25.0,
    ) -> PlayerWeekPlan:
        return PlayerWeekPlan(
            player_id=pid,
            player_name=name,
            player_key=name.lower(),
            team="CHA",
            positions=("PG",),
            injury_status=None,
            slot=slot,
            status=status,
            sleeper_score=score,
            played_games=played,
            remaining_games=rem,
            ev_total=ev,
            ev_cutoff_next=None,
            win_opt_cutoff=None,
            p_win_lock=None,
            p_win_pass=None,
            win_prob_delta=None,
            recommendation="LOCKED" if status == "LOCKED_USER" else "PASS",
            draws=np.linspace(15.0, 35.0, 200) if rem and status not in {"LOCKED_USER", "LOCKED_EARLIER", "FINAL"} else np.full(200, score or ev),
        )

    my_plans = {
        "lamelo": _mk_plan(
            "lamelo",
            "LaMelo Ball",
            "PG",
            "LOCKED_USER",
            26.0,
            played=[
                {"date": "2026-12-14", "fpts": 26.0, "label": "12/14 @ UTA"},
                {"date": "2026-12-16", "fpts": 35.5, "label": "12/16 vs LAL"},
            ],
            rem=[{"date": "2026-12-18", "mu": 32.0, "down_sd": 8.0, "up_sd": 9.0, "label": "Fri 12/18 @ BOS"}],
            ev=26.0,
        ),
        "p2": _mk_plan("p2", "Player Two", "SG", "UPCOMING", 0.0, played=[{"date": "2026-12-14", "fpts": 28.0}], rem=[{"date": "2026-12-18", "mu": 24.0, "down_sd": 6.0, "up_sd": 7.0, "label": "Fri 12/18"}]),
        "p3": _mk_plan("p3", "Player Three", "SF", "UPCOMING", 0.0, played=[{"date": "2026-12-14", "fpts": 22.0}], rem=[{"date": "2026-12-18", "mu": 22.0, "down_sd": 6.0, "up_sd": 7.0, "label": "Fri 12/18"}]),
    }
    opp_plans = {
        "o1": _mk_plan("o1", "Opp One", "PG", "UPCOMING", 0.0, played=[{"date": "2026-12-14", "fpts": 30.0}], rem=[{"date": "2026-12-18", "mu": 26.0, "down_sd": 7.0, "up_sd": 7.0, "label": "Fri 12/18"}]),
        "o2": _mk_plan("o2", "Opp Two", "SG", "UPCOMING", 0.0, played=[{"date": "2026-12-14", "fpts": 19.0}], rem=[{"date": "2026-12-18", "mu": 21.0, "down_sd": 5.0, "up_sd": 6.0, "label": "Fri 12/18"}]),
        "o3": _mk_plan("o3", "Opp Three", "C", "UPCOMING", 0.0, played=[{"date": "2026-12-14", "fpts": 15.0}], rem=[{"date": "2026-12-18", "mu": 18.0, "down_sd": 5.0, "up_sd": 6.0, "label": "Fri 12/18"}]),
    }
    my_tot = sum(p.draws for p in my_plans.values())
    opp_tot = sum(p.draws for p in opp_plans.values())
    wk_sched = pd.DataFrame([
        {"game_date": pd.Timestamp("2026-12-14")},
        {"game_date": pd.Timestamp("2026-12-16")},
        {"game_date": pd.Timestamp("2026-12-18")},
    ])
    hist_df = pd.DataFrame([
        {"game_date": pd.Timestamp("2026-12-10"), "player_key": "lamelo ball", "pts": 20, "reb": 5, "ast": 5, "stl": 1, "blk": 0, "fg3m": 2, "tov": 2},
        {"game_date": pd.Timestamp("2026-12-16"), "player_key": "lamelo ball", "pts": 40, "reb": 8, "ast": 8, "stl": 2, "blk": 0, "fg3m": 5, "tov": 2},
    ])
    traj = compute_weekly_win_trajectory(
        my_res={"total_draws": my_tot, "plans": my_plans},
        opp_res={"total_draws": opp_tot, "plans": opp_plans},
        history_df=hist_df,
        week_schedule_df=wk_sched,
        scoring={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
        team_a_name="Me",
        team_b_name="Opp",
    )
    by_key = {pt["key"]: pt for pt in traj["points"]}
    # Mon 12/14 should contain LaMelo (locked=True at 26.0) AND other_players (6 total events - 4 shown = 2)
    mon = by_key["2026-12-14"]
    lamelo_mon = [c for c in mon["contributors"] if c["player_id"] == "lamelo"]
    assert len(lamelo_mon) == 1
    assert lamelo_mon[0]["actual"] == 26.0
    assert lamelo_mon[0]["locked"] is True
    assert mon["other_players"] is not None
    assert mon["other_players"]["count"] == 2

    # Wed 12/16 (post-lock game 35.5) must NOT exist anywhere in past points
    assert "2026-12-16" not in by_key

    # Fri 12/18 future day must NOT include locked LaMelo
    fri = by_key["2026-12-18"]
    assert all(c["player_id"] != "lamelo" for c in fri["contributors"])
    assert fri["all_contributors_count"] == 5
    assert fri["other_players"] is not None and fri["other_players"]["count"] == 1

    # Projected scores reconcile cleanly from Start -> Mon 12/14 -> Now -> Fri 12/18
    import pytest
    start_pt = by_key["start"]
    now_pt = by_key["now"]
    assert traj["current_proj_a"] == now_pt["proj_a"]
    assert traj["current_proj_b"] == now_pt["proj_b"]
    assert start_pt["proj_a"] + mon["day_pts_a"] == pytest.approx(now_pt["proj_a"], abs=0.2)
    assert start_pt["proj_b"] + mon["day_pts_b"] == pytest.approx(now_pt["proj_b"], abs=0.2)
    assert fri["proj_a"] == now_pt["proj_a"] and fri["proj_b"] == now_pt["proj_b"]


def test_analyze_matchup_standalone_and_center_slot():
    import pytest
    from sleeper_lockin.config import load_config
    from sleeper_lockin.engine.lockin_dp import analyze_matchup
    from sleeper_lockin.model import LockInHybridModel

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    nba_today = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=11)).tz_localize(None).normalize()
    g_today = nba_today.strftime("%Y-%m-%d")
    g_fut = (nba_today + pd.Timedelta(days=2)).strftime("%Y-%m-%d")

    players_db = {
        "m1": PlayerInfo("m1", "Aday Mara", "aday mara", "DET", ("PF", "C"), None, "ACT"),
        "f1": PlayerInfo("f1", "Fwd One", "fwd one", "BOS", ("SF", "PF"), None, "ACT"),
        "f2": PlayerInfo("f2", "Fwd Two", "fwd two", "NYK", ("PF",), None, "ACT"),
        "o1": PlayerInfo("o1", "Opp Guy", "opp guy", "LAL", ("PF",), None, "ACT"),
    }
    hist_rows = []
    for pid, name, key, tm, pts in [
        ("m1", "Aday Mara", "aday mara", "DET", 28.0),
        ("f1", "Fwd One", "fwd one", "BOS", 24.0),
        ("f2", "Fwd Two", "fwd two", "NYK", 22.0),
        ("o1", "Opp Guy", "opp guy", "LAL", 24.0),
    ]:
        hist_rows.append(
            {
                "game_id": f"h_{pid}",
                "game_date": "2026-12-01",
                "season": 2026,
                "player_id": pid,
                "player_name": name,
                "player_key": key,
                "team": tm,
                "opponent": "CHI",
                "home": 1.0,
                "minutes": 30.0,
                "pts": pts,
                "reb": 6.0,
                "ast": 3.0,
                "stl": 1.0,
                "blk": 1.0,
                "fg3m": 1.0,
                "tov": 1.0,
                "fgm": 9.0,
                "fga": 18.0,
                "ftm": 4.0,
                "fta": 5.0,
                "pos_bucket": "F",
                "starter": 1.0,
                "vegas_total": 222.0,
                "team_spread": -2.0,
            }
        )
    hist_df = pd.DataFrame(hist_rows)
    wk_sched = pd.DataFrame([
        {"game_id": "gd1", "game_date": pd.Timestamp(g_today), "team": tm, "opponent": "CHI", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 222.0, "team_spread": -2.0}
        for tm in ("DET", "BOS", "NYK", "LAL")
    ] + [
        {"game_id": f"gf_{tm}", "game_date": pd.Timestamp(g_fut), "team": tm, "opponent": "MIA", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 220.0, "team_spread": 2.0}
        for tm in ("DET", "BOS", "NYK", "LAL")
    ])
    my_team = TeamState(1, "u1", "me", 5, 2, 0, 1000.0, 900.0, ["m1", "f1", "f2"], ["m1", "f1", "f2"], [], {"m1": 52.0}, 1, 52.0)
    opp_team = TeamState(2, "u2", "opp", 4, 3, 0, 950.0, 940.0, ["o1"], ["o1"], [], {}, 1, 0.0)
    snap = LeagueSnapshot(
        league_id="L1",
        league_name="Test",
        season="2026",
        week=9,
        season_start_date="2026-10-20",
        playoff_week_start=22,
        playoff_teams=6,
        num_teams=2,
        roster_positions=["PF", "F", "C", "BN"],
        scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5, "ff": -2.0, "tf": -2.0},
        teams={1: my_team, 2: opp_team},
        players_db=players_db,
        rostered_ids={"m1", "f1", "f2", "o1"},
        free_agent_ids=[],
        injured_out_keys_by_team={},
        live_week=9,
        week_player_games={"m1": [{"game_id": "sg1", "date": g_today, "team": "DET", "opponent": "CHI", "fpts": 52.0, "ff": 0.0, "tf": 0.0}]},
    )
    ma = analyze_matchup(my_team, opp_team, snap, hist_df, wk_sched, model, n_sims=600, seed=42)
    m_dec = next(d for d in ma["decisions"] if d["player_id"] == "m1")
    assert m_dec["recommendation"] == "LOCK"
    assert m_dec["best_lock_slot"] == "C"
    assert m_dec["standalone_recommendation"] in {"LOCK", "PASS"}
    assert m_dec["standalone_best_slot"] in {"PF", "F", "C"}
    assert m_dec["standalone_win_prob_delta"] is not None


def test_win_prob_consistency_across_matchup_holistic_decisions_trajectory_and_league():
    import pytest
    from sleeper_lockin.config import load_config
    from sleeper_lockin.engine.lockin_dp import analyze_league_week, analyze_matchup
    from sleeper_lockin.model import LockInHybridModel

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    nba_today = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=11)).tz_localize(None).normalize()
    g_today = nba_today.strftime("%Y-%m-%d")
    g_fut1 = (nba_today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    g_fut2 = (nba_today + pd.Timedelta(days=2)).strftime("%Y-%m-%d")

    players_db = {
        "m1": PlayerInfo("m1", "Guard Alpha", "guard alpha", "DET", ("PG", "SG"), None, "ACT"),
        "m2": PlayerInfo("m2", "Big Beta", "big beta", "BOS", ("PF", "C"), None, "ACT"),
        "m3": PlayerInfo("m3", "Wing Gamma", "wing gamma", "NYK", ("SF", "PF"), None, "ACT"),
        "o1": PlayerInfo("o1", "Opp Guard", "opp guard", "LAL", ("PG", "SG"), None, "ACT"),
        "o2": PlayerInfo("o2", "Opp Big", "opp big", "MIA", ("PF", "C"), None, "ACT"),
    }
    hist_rows = []
    for pid, name, key, tm, pts in [
        ("m1", "Guard Alpha", "guard alpha", "DET", 24.0),
        ("m2", "Big Beta", "big beta", "BOS", 26.0),
        ("m3", "Wing Gamma", "wing gamma", "NYK", 22.0),
        ("o1", "Opp Guard", "opp guard", "LAL", 25.0),
        ("o2", "Opp Big", "opp big", "MIA", 24.0),
    ]:
        hist_rows.append(
            {
                "game_id": f"h_{pid}",
                "game_date": "2026-12-01",
                "season": 2026,
                "player_id": pid,
                "player_name": name,
                "player_key": key,
                "team": tm,
                "opponent": "CHI",
                "home": 1.0,
                "minutes": 32.0,
                "pts": pts,
                "reb": 5.0,
                "ast": 4.0,
                "stl": 1.0,
                "blk": 1.0,
                "fg3m": 2.0,
                "tov": 1.5,
                "fgm": 8.0,
                "fga": 17.0,
                "ftm": 4.0,
                "fta": 5.0,
                "pos_bucket": "G",
                "starter": 1.0,
                "vegas_total": 224.0,
                "team_spread": -2.0,
            }
        )
    hist_df = pd.DataFrame(hist_rows)
    wk_sched = pd.DataFrame(
        [
            {"game_id": f"gt_{tm}", "game_date": pd.Timestamp(g_today), "team": tm, "opponent": "CHI", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 224.0, "team_spread": -2.0}
            for tm in ("DET", "BOS", "NYK", "LAL", "MIA")
        ]
        + [
            {"game_id": f"gf1_{tm}", "game_date": pd.Timestamp(g_fut1), "team": tm, "opponent": "SAS", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 221.0, "team_spread": 2.0}
            for tm in ("DET", "BOS", "NYK", "LAL", "MIA")
        ]
        + [
            {"game_id": f"gf2_{tm}", "game_date": pd.Timestamp(g_fut2), "team": tm, "opponent": "PHX", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 226.0, "team_spread": -1.5}
            for tm in ("DET", "BOS", "NYK", "LAL", "MIA")
        ]
    )
    my_team = TeamState(1, "u1", "me", 5, 2, 0, 1000.0, 900.0, ["m1", "m2", "m3"], ["m1", "m2", "m3"], [], {"m1": 24.5, "m2": 31.0}, 1, 55.5)
    opp_team = TeamState(2, "u2", "opp", 4, 3, 0, 950.0, 940.0, ["o1", "o2"], ["o1", "o2"], [], {"o1": 26.0}, 1, 26.0)
    snap = LeagueSnapshot(
        league_id="L1",
        league_name="Test",
        season="2026",
        week=9,
        season_start_date="2026-10-20",
        playoff_week_start=22,
        playoff_teams=6,
        num_teams=2,
        roster_positions=["PG", "C", "UTIL", "BN"],
        scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5, "ff": -2.0, "tf": -2.0},
        teams={1: my_team, 2: opp_team},
        players_db=players_db,
        rostered_ids={"m1", "m2", "m3", "o1", "o2"},
        free_agent_ids=[],
        injured_out_keys_by_team={},
        live_week=9,
        week_player_games={
            "m1": [{"game_id": "sg1", "date": g_today, "team": "DET", "opponent": "CHI", "fpts": 24.5, "ff": 0.0, "tf": 0.0}],
            "m2": [{"game_id": "sg2", "date": g_today, "team": "BOS", "opponent": "CHI", "fpts": 31.0, "ff": 0.0, "tf": 0.0}],
            "o1": [{"game_id": "so1", "date": g_today, "team": "LAL", "opponent": "CHI", "fpts": 26.0, "ff": 0.0, "tf": 0.0}],
        },
    )

    ma = analyze_matchup(my_team, opp_team, snap, hist_df, wk_sched, model, n_sims=10_000, seed=42)
    lw = analyze_league_week(snap, hist_df, wk_sched, model, n_sims=4_000, seed=42)

    # 1. Pass All holistic plan matches baseline Top Matchup Win% & Mean EV
    pass_plans = [p for p in ma["holistic_plans"] if p["n_locks"] == 0]
    assert len(pass_plans) == 1
    assert pass_plans[0]["win_prob"] == pytest.approx(ma["win_prob"], abs=1e-4)
    assert pass_plans[0]["ev"] == pytest.approx(round(ma["my"]["mean"], 1), abs=0.1)

    # 2. Recommended holistic plan achieves highest Win% among returned plans
    rec_plan = next(p for p in ma["holistic_plans"] if p["plan_id"] == "recommended")
    assert all(rec_plan["win_prob"] >= p["win_prob"] - 1e-4 for p in ma["holistic_plans"])

    # 3. Every 1-lock holistic plan matches the corresponding decision card slot_option identically
    for p in ma["holistic_plans"]:
        if p["n_locks"] == 1:
            lk = p["locks"][0]
            dec = next(d for d in ma["decisions"] if d["player_id"] == lk["player_id"])
            opt = next(o for o in dec["slot_options"] if o.get("available") and o["slot"] == lk["slot"])
            assert opt["flex_win_prob"] == pytest.approx(p["win_prob"], abs=1e-4)
            assert opt["flex_ev"] == pytest.approx(p["ev"], abs=0.1)

    # 4. Win trajectory anchor matches Top Matchup Win% and margin SD
    assert ma["win_trajectory"]["current_win_prob"] == pytest.approx(ma["win_prob"], abs=1e-4)
    assert ma["win_trajectory"]["current_sd"] == pytest.approx(ma["margin_sd"], abs=0.1)

    # 5. League Matchups H2H matches Game-Day even with different n_sims
    lw_mu = lw["matchups"][0]
    if lw_mu["team_a_id"] == 1:
        assert lw_mu["win_prob_a"] == pytest.approx(ma["win_prob"], abs=1e-4)
        assert lw_mu["win_prob_low_a"] == pytest.approx(ma["win_prob_low"], abs=1e-4)
        assert lw_mu["win_prob_high_a"] == pytest.approx(ma["win_prob_high"], abs=1e-4)
    else:
        assert (1.0 - lw_mu["win_prob_a"]) == pytest.approx(ma["win_prob"], abs=1e-4)
    assert lw["teams"][1]["mean"] == pytest.approx(ma["my"]["mean"], abs=1e-4)
    assert lw["teams"][2]["mean"] == pytest.approx(ma["opp"]["mean"], abs=1e-4)


def test_same_pos_min_vacuum_parity_dynamic_anchor_and_1500_rollout_cache():
    import pytest
    from sleeper_lockin.engine.lockin_dp import CANONICAL_SLOT_SIMS, build_slot_sharing_context, simulate_optimal_slot_sharing
    from sleeper_lockin.model import LockInHybridModel

    assert CANONICAL_SLOT_SIMS == 1500

    # Build 5 team games for MIN with 2 rotation guards (lamelo, ant), 1 extra guard (bones), and 1 center (rudy).
    # On game 6, ant + bones sit out (G wipeout: 34m + 22m = 56m), while rudy (C) plays!
    d0 = pd.Timestamp("2026-11-01")
    dates = [d0 + pd.Timedelta(days=x) for x in (0, 2, 4, 6, 8, 9)]
    roster = [
        ("p_lamelo", "LaMelo Ball", "lamelo ball", "G", 28.0, 22.0),
        ("p_ant", "Anthony Edwards", "anthony edwards", "G", 34.0, 30.0),
        ("p_bones", "Bones Hyland", "bones hyland", "G", 22.0, 14.0),
        ("p_rudy", "Rudy Gobert", "rudy gobert", "C", 30.0, 20.0),
    ]
    rows = []
    for gi, gd in enumerate(dates):
        for pid, name, key, pb, mins, pts in roster:
            if gi == 5 and key in {"anthony edwards", "bones hyland"}:
                continue
            rows.append(
                {
                    "game_id": f"g_{gi}",
                    "game_date": gd,
                    "season": 2026,
                    "player_id": pid,
                    "player_name": name,
                    "player_key": key,
                    "team": "MIN",
                    "opponent": "LAL",
                    "home": 1.0,
                    "minutes": mins,
                    "pts": pts,
                    "reb": 5.0,
                    "ast": 5.0,
                    "stl": 1.0,
                    "blk": 0.5,
                    "fg3m": 2.0,
                    "tov": 2.0,
                    "fgm": 7.0,
                    "fga": 16.0,
                    "ftm": 3.0,
                    "fta": 4.0,
                    "pos_bucket": pb,
                    "starter": 1.0,
                    "vegas_total": 225.0,
                    "team_spread": -2.0,
                }
            )
    full_df = pd.DataFrame(rows)
    feat_hist = engineer_causal_features(full_df)
    g6_rows = feat_hist[feat_hist["game_id"] == "g_5"].set_index("player_key")

    # On game 6 (B2B: day 9 vs day 8 -> rest=1 -> is_b2b=1.0), G missing mins = (34 + 22)/36 = 1.556
    assert g6_rows.loc["lamelo ball", "is_b2b"] == 1.0
    assert g6_rows.loc["lamelo ball", "same_pos_min_vacuum"] == pytest.approx((34.0 + 22.0) / 36.0, abs=1e-4)
    assert g6_rows.loc["rudy gobert", "same_pos_min_vacuum"] == 0.0
    assert g6_rows.loc["rudy gobert", "team_min_vacuum"] == pytest.approx((34.0 + 22.0) / 48.0, abs=1e-4)

    # Check live parity against pre-game 6 history
    pre_df = full_df[full_df["game_id"] != "g_5"].copy()
    up_df = pd.DataFrame([{"game_id": "g_5", "game_date": dates[5], "team": "MIN", "opponent": "LAL", "home": 1.0, "vegas_total": 225.0, "team_spread": -2.0}])
    live_df = build_live_player_features(
        pre_df,
        up_df,
        player_team_map={"lamelo ball": "MIN", "rudy gobert": "MIN"},
        injured_out_keys_by_team={"MIN": {"anthony edwards", "bones hyland"}},
        player_pos_map={"lamelo ball": "G", "rudy gobert": "C"},
    ).set_index("player_key")
    for col in ("same_pos_min_vacuum", "team_min_vacuum", "is_b2b", "fpm_ewma_5g", "usage_rate_ewma_5g"):
        assert live_df.loc["lamelo ball", col] == pytest.approx(g6_rows.loc["lamelo ball", col], abs=1e-6)
        assert live_df.loc["rudy gobert", col] == pytest.approx(g6_rows.loc["rudy gobert", col], abs=1e-6)

    # Verify _anchor gives higher structural weight when same_pos_min_vacuum is elevated
    m = LockInHybridModel()
    X_zero = np.zeros((1, len(V6_FEATURES)), dtype=float)
    X_vac = np.zeros((1, len(V6_FEATURES)), dtype=float)
    X_zero[0, V6_FEATURES.index("season_avg_fpts")] = 20.0
    X_zero[0, V6_FEATURES.index("ewma_10g_fpts")] = 20.0
    X_zero[0, V6_FEATURES.index("regressed_fpm")] = 0.75
    X_vac[:] = X_zero
    X_vac[0, V6_FEATURES.index("same_pos_min_vacuum")] = 2.0
    anc_zero = m._anchor(X_zero, np.array([39.0]))[0]
    anc_vac = m._anchor(X_vac, np.array([39.0]))[0]
    assert anc_vac > anc_zero + 1.5

    # Verify rollout cache in ctx returns identical cached object when idx_sub is None
    plans = {
        "p1": PlayerWeekPlan("p1", "Guard A", "guard a", "MIN", ("PG",), None, "PG", "UPCOMING", 0.0, [{"game_id": "sg1", "date": "2026-12-18", "tipoff_utc": "2026-12-19T00:00:00Z", "mu": 24.0, "down_sd": 5.0, "up_sd": 6.0}], 24.0, None, None, None, None, None, "UPCOMING", np.full(1500, 24.0)),
    }
    ctx = build_slot_sharing_context(plans, game_shock_map=None, n_sims=5000, seed=99)
    assert ctx is not None and ctx["n_sims"] == 1500
    r1 = simulate_optimal_slot_sharing(ctx, ["PG"], 0.0, set())
    r2 = simulate_optimal_slot_sharing(ctx, ["PG"], 0.0, set())
    assert r1 is r2


def test_configurable_slot_sims_scales_eval_draws_and_preserves_consistency():
    import pytest
    from sleeper_lockin.config import load_config
    from sleeper_lockin.engine.lockin_dp import analyze_league_week, analyze_matchup
    from sleeper_lockin.model import LockInHybridModel

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    nba_today = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=11)).tz_localize(None).normalize()
    g_fut1 = (nba_today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    g_fut2 = (nba_today + pd.Timedelta(days=2)).strftime("%Y-%m-%d")

    players_db = {
        "m1": PlayerInfo("m1", "Guard Alpha", "guard alpha", "DET", ("PG", "SG"), None, "ACT"),
        "o1": PlayerInfo("o1", "Opp Guard", "opp guard", "LAL", ("PG", "SG"), None, "ACT"),
    }
    hist_df = pd.DataFrame([
        {"game_id": f"h_{p}", "game_date": "2026-12-01", "season": 2026, "player_id": p, "player_name": n, "player_key": k, "team": t, "opponent": "CHI", "home": 1.0, "minutes": 30.0, "pts": 24.0, "reb": 5.0, "ast": 4.0, "stl": 1.0, "blk": 1.0, "fg3m": 2.0, "tov": 1.0, "fgm": 8.0, "fga": 16.0, "ftm": 4.0, "fta": 5.0, "pos_bucket": "G", "starter": 1.0, "vegas_total": 222.0, "team_spread": -2.0}
        for p, n, k, t in [("m1", "Guard Alpha", "guard alpha", "DET"), ("o1", "Opp Guard", "opp guard", "LAL")]
    ])
    wk_sched = pd.DataFrame([
        {"game_id": f"g1_{tm}", "game_date": pd.Timestamp(g_fut1), "team": tm, "opponent": "SAS", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 222.0, "team_spread": -2.0}
        for tm in ("DET", "LAL")
    ] + [
        {"game_id": f"g2_{tm}", "game_date": pd.Timestamp(g_fut2), "team": tm, "opponent": "PHX", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 220.0, "team_spread": 2.0}
        for tm in ("DET", "LAL")
    ])
    my_team = TeamState(1, "u1", "me", 5, 2, 0, 1000.0, 900.0, ["m1"], ["m1"], [], {}, 1, 0.0)
    opp_team = TeamState(2, "u2", "opp", 4, 3, 0, 950.0, 940.0, ["o1"], ["o1"], [], {}, 1, 0.0)
    snap = LeagueSnapshot(
        league_id="L1",
        league_name="Test",
        season="2026",
        week=9,
        season_start_date="2026-10-20",
        playoff_week_start=22,
        playoff_teams=6,
        num_teams=2,
        roster_positions=["PG", "BN"],
        scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
        teams={1: my_team, 2: opp_team},
        players_db=players_db,
        rostered_ids={"m1", "o1"},
        free_agent_ids=[],
        injured_out_keys_by_team={},
        live_week=9,
    )
    ma_600 = analyze_matchup(my_team, opp_team, snap, hist_df, wk_sched, model, n_sims=6000, seed=42, slot_sims=600)
    ma_3000 = analyze_matchup(my_team, opp_team, snap, hist_df, wk_sched, model, n_sims=6000, seed=42, slot_sims=3000)
    lw_3000 = analyze_league_week(snap, hist_df, wk_sched, model, n_sims=6000, seed=42, slot_sims=3000)

    assert len(ma_600["my"]["slot_eval_draws"]) == 600
    assert len(ma_3000["my"]["slot_eval_draws"]) == 3000
    assert ma_3000["win_trajectory"]["current_win_prob"] == pytest.approx(ma_3000["win_prob"], abs=1e-4)
    mu3 = lw_3000["matchups"][0]
    wp_lw = mu3["win_prob_a"] if mu3["team_a_id"] == 1 else (1.0 - mu3["win_prob_a"])
    assert wp_lw == pytest.approx(ma_3000["win_prob"], abs=1e-4)


def test_player_specific_play_prob_age_b2b_durability_and_body_part():
    import pytest
    from sleeper_lockin.engine.lockin_dp import compute_game_play_prob
    from sleeper_lockin.engine.trades import default_ros_health_prob

    assert compute_game_play_prob(None) == pytest.approx(0.96, abs=1e-9)
    assert compute_game_play_prob("Probable") == pytest.approx(0.90, abs=1e-9)
    assert compute_game_play_prob("Questionable") == pytest.approx(0.65, abs=1e-9)
    assert compute_game_play_prob("Out", age=22.0, avail_rate=0.95) == 0.0

    p_vet_b2b = compute_game_play_prob(
        None, age=36.0, is_b2b=1.0, games_last_7d=4.0, avail_rate=0.72, height_in=84.0, bmi=26.5
    )
    p_young_b2b = compute_game_play_prob(
        None, age=22.0, is_b2b=1.0, games_last_7d=3.0, avail_rate=0.94, height_in=76.0, bmi=22.5
    )
    p_vet_rest = compute_game_play_prob(
        None, age=36.0, is_b2b=0.0, games_last_7d=3.0, avail_rate=0.72, height_in=84.0, bmi=26.5
    )
    assert 0.72 <= p_vet_b2b < p_vet_rest < 0.96
    assert p_vet_b2b < p_young_b2b - 0.10

    p_ham = compute_game_play_prob("Questionable", injury_body_part="Right Hamstring")
    p_thumb = compute_game_play_prob("Questionable", injury_body_part="Left Thumb")
    assert p_ham < p_thumb
    assert 0.35 <= p_ham <= 0.80

    assert default_ros_health_prob(None) == pytest.approx(0.96, abs=1e-9)
    assert default_ros_health_prob("Out") == pytest.approx(0.70, abs=1e-9)
    ros_vet = default_ros_health_prob(None, age=36.0, avail_rate=0.70, height_in=84.0)
    ros_young = default_ros_health_prob(None, age=22.0, avail_rate=0.94, height_in=77.0)
    assert ros_vet < ros_young
    assert default_ros_health_prob("Out", injury_body_part="Hamstring") < default_ros_health_prob("Out", injury_body_part="Thumb")


def test_markov_injury_carryover_and_early_exit_tail():
    import pytest
    from sleeper_lockin.engine.lockin_dp import _sample_play_sequence, simulate_skewed_draws

    rng = np.random.default_rng(123)
    p1, p2 = _sample_play_sequence([0.92, 0.92], 60_000, rng, is_b2b_flags=[0.0, 0.0], injury_status=None)
    cond_play = float(np.mean(p2[p1]))
    cond_miss = float(np.mean(p2[~p1]))
    assert cond_play == pytest.approx(0.92, abs=0.015)
    assert cond_miss == pytest.approx(0.38, abs=0.03)

    rng_b = np.random.default_rng(124)
    pb1, pb2 = _sample_play_sequence([0.92, 0.92], 60_000, rng_b, is_b2b_flags=[0.0, 1.0], injury_status=None)
    cond_miss_b2b = float(np.mean(pb2[~pb1]))
    assert cond_miss_b2b == pytest.approx(0.72, abs=0.03)
    assert cond_miss_b2b > cond_miss + 0.25

    rng_e0 = np.random.default_rng(777)
    rng_e1 = np.random.default_rng(777)
    d0 = simulate_skewed_draws(30.0, 6.0, 7.0, 80_000, rng_e0, early_exit_prob=0.0)
    d1 = simulate_skewed_draws(30.0, 6.0, 7.0, 80_000, rng_e1, early_exit_prob=0.05)
    assert float(np.mean(d1)) == pytest.approx(30.0, abs=0.25)
    tail0 = float(np.mean(d0 < 12.0))
    tail1 = float(np.mean(d1 < 12.0))
    assert tail1 > tail0 + 0.015


def test_v62_player_specific_causal_features_and_parity():
    import pytest
    from sleeper_lockin.features import (
        MIN_FEATURE_NAMES,
        V6_FEATURES,
        build_live_player_features,
        compute_player_durability_stats,
        engineer_causal_features,
    )

    new_feats = [
        "player_age", "years_exp", "age_x_b2b", "player_height_in",
        "player_bmi", "fpts_cv_10g", "three_pt_rate_10g", "stocks_pm_10g",
    ]
    assert len(V6_FEATURES) == 41
    for f in new_feats:
        assert f in V6_FEATURES
    assert len(MIN_FEATURE_NAMES) == 20
    for f in new_feats:
        assert f not in MIN_FEATURE_NAMES

    dates = pd.to_datetime([
        "2026-11-01", "2026-11-03", "2026-11-05", "2026-11-07", "2026-11-09", "2026-11-10"
    ])
    rows = []
    for i, gd in enumerate(dates):
        # Ironman plays all 6 games; fragile player misses games 2 and 4 and exits early in game 3
        rows.append({
            "game_id": f"g_{i}", "game_date": gd, "season": 2026,
            "player_id": "p_iron", "player_name": "Iron Man", "player_key": "iron man",
            "team": "BOS", "opponent": "NYK", "home": 1.0,
            "minutes": 34.0, "pts": 22.0, "reb": 6.0, "ast": 5.0,
            "stl": 1.0, "blk": 1.0, "fg3m": 3.0, "tov": 2.0,
            "fgm": 8.0, "fga": 16.0, "ftm": 3.0, "fta": 4.0,
            "pos_bucket": "G", "starter": 1.0, "vegas_total": 224.0, "team_spread": -3.0,
        })
        if i not in {2, 4}:
            m_val = 10.0 if i == 3 else 30.0
            rows.append({
                "game_id": f"g_{i}", "game_date": gd, "season": 2026,
                "player_id": "p_frag", "player_name": "Fragile Big", "player_key": "fragile big",
                "team": "BOS", "opponent": "NYK", "home": 1.0,
                "minutes": m_val, "pts": 16.0, "reb": 9.0, "ast": 2.0,
                "stl": 0.0, "blk": 2.0, "fg3m": 0.0, "tov": 2.0,
                "fgm": 6.0, "fga": 12.0, "ftm": 4.0, "fta": 5.0,
                "pos_bucket": "C", "starter": 1.0, "vegas_total": 224.0, "team_spread": -3.0,
            })
    full_df = pd.DataFrame(rows)
    bio_map = {
        "iron man": {"age": 24.0, "birth_date": "2002-11-10", "years_exp": 3, "height_in": 76.0, "weight_lb": 205.0, "injury_body_part": None},
        "fragile big": {"age": 34.0, "birth_date": "1992-11-10", "years_exp": 12, "height_in": 84.0, "weight_lb": 255.0, "injury_body_part": "Knee"},
    }
    eng = engineer_causal_features(full_df, player_bio_map=bio_map)
    g5 = eng[eng["game_id"] == "g_5"].set_index("player_key")

    pre_df = full_df[full_df["game_id"] != "g_5"].copy()
    up_df = pd.DataFrame([{
        "game_id": "g_5", "game_date": dates[5], "team": "BOS", "opponent": "NYK",
        "home": 1.0, "vegas_total": 224.0, "team_spread": -3.0,
    }])
    live = build_live_player_features(
        pre_df,
        up_df,
        player_team_map={"iron man": "BOS", "fragile big": "BOS"},
        injured_out_keys_by_team={},
        player_pos_map={"iron man": "G", "fragile big": "C"},
        player_bio_map=bio_map,
    ).set_index("player_key")

    for col in new_feats:
        assert live.loc["iron man", col] == pytest.approx(g5.loc["iron man", col], abs=1e-5)
        assert live.loc["fragile big", col] == pytest.approx(g5.loc["fragile big", col], abs=1e-5)

    assert g5.loc["fragile big", "age_x_b2b"] == pytest.approx(9.0, abs=0.05)
    assert g5.loc["iron man", "age_x_b2b"] == pytest.approx(0.0, abs=1e-5)
    dur = compute_player_durability_stats(pre_df)
    assert dur["iron man"]["avail_rate"] > dur["fragile big"]["avail_rate"]
    assert dur["fragile big"]["early_exit_rate"] > dur["iron man"]["early_exit_rate"]
    assert live.loc["fragile big", "injury_body_part"] == "Knee"


def test_breakout_role_stickiness_4_factors_and_mara_squeeze():
    from sleeper_lockin.engine.breakout import compute_role_stickiness_and_breakout_profiles

    dates = pd.date_range("2026-10-20", periods=14, freq="2D")
    rows = []
    for i, gd in enumerate(dates):
        # OKC wins all games (contender), WAS loses all games (tanking)
        def _row(gid, tm, opp, pid, name, pk, mins, pts, pos_b="F"):
            return {
                "game_id": gid, "game_date": gd, "season": 2026,
                "player_id": pid, "player_name": name, "player_key": pk,
                "team": tm, "opponent": opp, "home": 1.0,
                "minutes": mins, "pts": pts, "reb": 5.0, "ast": 3.0,
                "stl": 1.0, "blk": 1.0, "fg3m": 1.0, "tov": 1.0,
                "fgm": 6.0, "fga": 12.0, "ftm": 2.0, "fta": 3.0,
                "pos_bucket": pos_b, "starter": 1.0 if mins >= 24 else 0.0,
                "vegas_total": 225.0, "team_spread": -4.0,
            }
        # OKC contender games
        rows.append(_row(f"okc_{i}", "OKC", "WAS", "sga", "SGA", "sga", 34.0, 40.0, "G"))
        rows.append(_row(f"okc_{i}", "OKC", "WAS", "ih", "Hartenstein", "hartenstein", 28.0, 20.0, "C"))
        if i < 3:
            rows.append(_row(f"okc_{i}", "OKC", "WAS", "chet", "Chet Holmgren", "chet holmgren", 30.0, 24.0, "C"))
            rows.append(_row(f"okc_{i}", "OKC", "WAS", "mara", "Aday Mara", "aday mara", 13.0, 10.0, "C"))
            rows.append(_row(f"okc_{i}", "OKC", "WAS", "purec", "Vet Backup", "vet backup", 12.0, 6.0, "C"))
        else:
            rows.append(_row(f"okc_{i}", "OKC", "WAS", "mara", "Aday Mara", "aday mara", 26.0, 26.0, "C"))
            rows.append(_row(f"okc_{i}", "OKC", "WAS", "purec", "Vet Backup", "vet backup", 22.0, 12.0, "C"))

        # WAS tanking games
        rows.append(_row(f"okc_{i}", "WAS", "OKC", "wg", "Tank Guard", "tank guard", 30.0, 15.0, "G"))
        if i < 3:
            rows.append(_row(f"okc_{i}", "WAS", "OKC", "oldv", "Old Vet", "old vet", 30.0, 15.0, "F"))
            rows.append(_row(f"okc_{i}", "WAS", "OKC", "irw", "IR Wing", "ir wing", 28.0, 10.0, "F"))
            rows.append(_row(f"okc_{i}", "WAS", "OKC", "yw", "Young Wing", "young wing", 14.0, 10.0, "F"))
        else:
            rows.append(_row(f"okc_{i}", "WAS", "OKC", "yw", "Young Wing", "young wing", 28.0, 26.0, "F"))

    hist_df = pd.DataFrame(rows)
    pdb = {
        "sga": PlayerInfo("sga", "SGA", "sga", "OKC", ("PG", "SG"), None, "ACT", age=28.0, years_exp=8),
        "ih": PlayerInfo("ih", "Hartenstein", "hartenstein", "OKC", ("C", "PF"), None, "ACT", age=28.0, years_exp=8),
        "chet": PlayerInfo("chet", "Chet Holmgren", "chet holmgren", "OKC", ("C", "PF"), "Out", "ACT", age=24.0, years_exp=3),
        "mara": PlayerInfo("mara", "Aday Mara", "aday mara", "OKC", ("C", "PF"), None, "ACT", age=21.7, years_exp=0),
        "purec": PlayerInfo("purec", "Vet Backup", "vet backup", "OKC", ("C",), None, "ACT", age=31.5, years_exp=9),
        "wg": PlayerInfo("wg", "Tank Guard", "tank guard", "WAS", ("PG",), None, "ACT", age=24.0, years_exp=3),
        "oldv": PlayerInfo("oldv", "Old Vet", "old vet", "WAS", ("SF",), "Out", "ACT", age=33.0, years_exp=11),
        "irw": PlayerInfo("irw", "IR Wing", "ir wing", "WAS", ("SF", "PF"), "IR", "ACT", age=26.0, years_exp=5),
        "yw": PlayerInfo("yw", "Young Wing", "young wing", "WAS", ("SF", "PF"), None, "ACT", age=21.0, years_exp=1),
    }
    snap = LeagueSnapshot(
        league_id="L1", league_name="Test", season="2026", week=10,
        season_start_date="2026-10-20", playoff_week_start=22, playoff_teams=6, num_teams=2,
        roster_positions=["PG", "C", "BN"], scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
        teams={1: TeamState(1, "u1", "me", 5, 2, 0, 1000.0, 900.0, ["sga"], ["sga"], [], {}, 1, 0.0)},
        players_db=pdb, rostered_ids={"sga"}, free_agent_ids=["mara", "purec", "yw"],
        injured_out_keys_by_team={"OKC": {"chet holmgren"}, "WAS": {"old vet", "ir wing"}},
        live_week=10,
    )
    profiles, ir_keep = compute_role_stickiness_and_breakout_profiles(hist_df, snap)
    assert profiles["young wing"]["retention_prob"] > profiles["vet backup"]["retention_prob"] + 0.35
    assert profiles["young wing"]["role_tag"] == "Sticky Breakout"
    assert profiles["vet backup"]["role_tag"] == "Short-Term Rental"
    assert profiles["aday mara"]["observed_vacuum_surge"] >= 12.0
    assert profiles["aday mara"]["n_other_same_pb_core"] >= 2
    assert profiles["aday mara"]["ros_role_mult"] < 1.0
    assert ir_keep["WAS"] > ir_keep["OKC"]


def test_waiver_short_term_vs_ros_and_ir_stashes():
    import pytest
    from sleeper_lockin.config import load_config
    from sleeper_lockin.engine.lockin_dp import analyze_matchup
    from sleeper_lockin.engine.waivers import rank_waiver_targets
    from sleeper_lockin.model import LockInHybridModel

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    nba_today = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=11)).tz_localize(None).normalize()
    g1 = (nba_today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    g2 = (nba_today + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    gn1 = (nba_today + pd.Timedelta(days=7)).strftime("%Y-%m-%d")

    pdb = {
        "m1": PlayerInfo("m1", "My Guard", "my guard", "DET", ("PG", "SG"), None, "ACT", age=25.0),
        "o1": PlayerInfo("o1", "Opp Guard", "opp guard", "LAL", ("PG", "SG"), None, "ACT", age=25.0),
        "fa1": PlayerInfo("fa1", "Active FA", "active fa", "DET", ("PG", "SG"), None, "ACT", age=22.0),
        "ir1": PlayerInfo("ir1", "IR Star", "ir star", "LAL", ("SF", "PF"), "IR", "ACT", age=24.0, injury_body_part="Knee"),
    }
    hist_rows = []
    for k_i in range(4):
        d = (nba_today - pd.Timedelta(days=10 - 2 * k_i)).strftime("%Y-%m-%d")
        for pid, nm, pk, tm, pts, mins in [
            ("m1", "My Guard", "my guard", "DET", 16.0, 26.0),
            ("o1", "Opp Guard", "opp guard", "LAL", 16.0, 26.0),
            ("fa1", "Active FA", "active fa", "DET", 22.0, 30.0),
            ("ir1", "IR Star", "ir star", "LAL", 28.0, 32.0),
        ]:
            hist_rows.append({
                "game_id": f"h_{k_i}_{tm}", "game_date": d, "season": 2026,
                "player_id": pid, "player_name": nm, "player_key": pk,
                "team": tm, "opponent": "CHI", "home": 1.0,
                "minutes": mins, "pts": pts, "reb": 5.0, "ast": 4.0,
                "stl": 1.0, "blk": 1.0, "fg3m": 2.0, "tov": 1.0,
                "fgm": 6.0, "fga": 14.0, "ftm": 2.0, "fta": 3.0,
                "pos_bucket": "G", "starter": 1.0, "vegas_total": 224.0, "team_spread": -2.0,
            })
    hist_df = pd.DataFrame(hist_rows)
    wk_sched = pd.DataFrame([
        {"game_id": f"w1_{tm}", "game_date": pd.Timestamp(g1), "team": tm, "opponent": "NYK", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 224.0, "team_spread": -2.0}
        for tm in ("DET", "LAL")
    ] + [
        {"game_id": f"w2_{tm}", "game_date": pd.Timestamp(g2), "team": tm, "opponent": "BOS", "home": 0.0, "completed": False, "is_nba_cup": False, "vegas_total": 224.0, "team_spread": 2.0}
        for tm in ("DET", "LAL")
    ])
    nxt_sched = pd.DataFrame([
        {"game_id": f"n1_{tm}", "game_date": pd.Timestamp(gn1), "team": tm, "opponent": "MIA", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 222.0, "team_spread": -1.0}
        for tm in ("DET", "LAL")
    ])
    my_team = TeamState(1, "u1", "me", 5, 2, 0, 1000.0, 900.0, ["m1"], ["m1"], [], {}, 1, 0.0)
    opp_team = TeamState(2, "u2", "opp", 4, 3, 0, 950.0, 940.0, ["o1"], ["o1"], [], {}, 1, 0.0)
    snap = LeagueSnapshot(
        league_id="L1", league_name="Test", season="2026", week=10,
        season_start_date="2026-10-20", playoff_week_start=22, playoff_teams=6, num_teams=2,
        roster_positions=["PG", "UTIL", "BN"], scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5},
        teams={1: my_team, 2: opp_team}, players_db=pdb, rostered_ids={"m1", "o1"},
        free_agent_ids=["fa1", "ir1"], injured_out_keys_by_team={"LAL": {"ir star"}}, live_week=10,
    )
    ma = analyze_matchup(my_team, opp_team, snap, hist_df, wk_sched, model, n_sims=2000, seed=42, slot_sims=400)
    ros_df = pd.DataFrame([
        {"player_id": "m1", "weekly_lockin_ev": 18.0, "healthy_weekly_ev": 18.5, "playoff_weekly_ev": 18.0, "ros_health_pct": 95.0, "rostered": True},
        {"player_id": "fa1", "weekly_lockin_ev": 23.0, "healthy_weekly_ev": 23.5, "playoff_weekly_ev": 24.0, "ros_health_pct": 96.0, "rostered": False},
        {"player_id": "ir1", "weekly_lockin_ev": 21.0, "healthy_weekly_ev": 31.0, "playoff_weekly_ev": 22.0, "ros_health_pct": 42.0, "rostered": False},
    ])
    wdf = rank_waiver_targets(
        snap, hist_df, wk_sched, nxt_sched, model, ma["my"], ma["opp"]["total_draws"],
        n_sims=2000, seed=42, ros_df=ros_df, include_ir_stashes=True,
    )
    required_cols = {
        "ros_weekly_ev", "ros_ev_gain", "ros_replaces", "playoff_weekly_ev",
        "ros_health_pct", "avail_rate_pct", "stickiness_pct", "breakout_score",
        "role_tag", "role_reason", "blended_score", "is_ir_stash",
    }
    assert required_cols.issubset(set(wdf.columns))
    assert list(wdf["player_id"]) == ["fa1", "ir1"]
    ir_row = wdf[wdf["player_id"] == "ir1"].iloc[0]
    assert bool(ir_row["is_ir_stash"]) is True
    assert ir_row["role_tag"] == "IR Stash"
    assert ir_row["rem_week_ev"] == 0.0
    assert ir_row["ros_weekly_ev"] == pytest.approx(21.0, abs=0.1)


class _FakeDocSnap:
    def __init__(self, data):
        self._data = data

    @property
    def exists(self):
        return self._data is not None

    def to_dict(self):
        import copy
        return copy.deepcopy(self._data) if self._data is not None else None


class _FakeDocRef:
    def __init__(self, store, doc_id):
        self._store = store
        self._doc_id = doc_id

    def get(self):
        return _FakeDocSnap(self._store.get(self._doc_id))

    def set(self, payload):
        import copy
        self._store[self._doc_id] = copy.deepcopy(payload)

    def delete(self):
        self._store.pop(self._doc_id, None)


class _FakeCollectionRef:
    def __init__(self, store):
        self._store = store

    def document(self, doc_id):
        return _FakeDocRef(self._store, doc_id)


class _FakeFirestoreClient:
    def __init__(self):
        self.collections = {}

    def collection(self, name):
        return _FakeCollectionRef(self.collections.setdefault(name, {}))


def test_cloud_auth_and_firestore_lock_store_isolation(tmp_path, monkeypatch):
    import json
    import pytest
    from fastapi.testclient import TestClient
    from sleeper_lockin.cloud_auth import FirebaseRuntimeConfig, load_firebase_runtime_config
    from sleeper_lockin.lock_store import FirestoreLockStateStore
    from sleeper_lockin.web.server import clear_caches, create_app

    # Missing config -> disabled locally, fail-closed on Cloud Run (K_SERVICE set)
    missing_cfg = load_firebase_runtime_config(tmp_path)
    assert missing_cfg.enabled is False
    assert missing_cfg.client_config is None
    monkeypatch.setenv("K_SERVICE", "sleeper-nba-lockin")
    with pytest.raises(RuntimeError):
        load_firebase_runtime_config(tmp_path)
    monkeypatch.delenv("K_SERVICE", raising=False)

    # Valid config -> enabled with public client fields only
    cfg_file = tmp_path / "firebase-applet-config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "apiKey": "test-api-key",
                "authDomain": "test.firebaseapp.com",
                "projectId": "test-proj",
                "appId": "1:123:web:abc",
                "firestoreDatabaseId": "lockin-db",
                "privateSecretShouldBeIgnored": "nope",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ADMIN_EMAILS", "admin@example.com")
    loaded = load_firebase_runtime_config(tmp_path)
    assert loaded.enabled is True
    assert loaded.project_id == "test-proj"
    assert loaded.firestore_database_id == "lockin-db"
    assert loaded.client_config is not None
    assert "privateSecretShouldBeIgnored" not in loaded.client_config
    assert "admin@example.com" in loaded.admin_emails
    from sleeper_lockin.cloud_auth import AuthUser, is_admin_user, verify_bearer_token
    empty_admin_cfg = FirebaseRuntimeConfig(enabled=True, client_config=loaded.client_config, project_id="test-proj", firestore_database_id="lockin-db", admin_emails=frozenset())
    sample_user = AuthUser(uid="uid_x", email="anyone@example.com", email_verified=True, name="Anyone")
    assert is_admin_user(sample_user, empty_admin_cfg) is False
    assert is_admin_user(AuthUser(uid="uid_a", email="admin@example.com", email_verified=True, name="Alice"), loaded) is True
    assert is_admin_user(AuthUser(uid="uid_a", email="admin@example.com", email_verified=False, name="Alice"), loaded) is False
    str_unv = verify_bearer_token(
        "Bearer fake",
        loaded,
        verifier=lambda _t: {"uid": "uid_s", "email": "admin@example.com", "email_verified": "false"},
    )
    assert str_unv is not None and str_unv.email_verified is False

    # Unit-test FirestoreLockStateStore isolation and cache invalidation
    fake_db = _FakeFirestoreClient()
    shared_cache = {}
    import threading
    shared_lock = threading.Lock()
    anon = FirestoreLockStateStore("test-proj", "lockin-db", owner_uid=None, client=fake_db, shared_cache=shared_cache, shared_lock=shared_lock)
    assert anon.get_week_lock_entries("L1", "2026", 10) == {}
    assert fake_db.collections == {}
    with pytest.raises(PermissionError):
        anon.set_player_lock("L1", "2026", 10, 1, "p1", True)

    sa = FirestoreLockStateStore("test-proj", "lockin-db", owner_uid="uid_a", client=fake_db, shared_cache=shared_cache, shared_lock=shared_lock)
    sb = FirestoreLockStateStore("test-proj", "lockin-db", owner_uid="uid_b", client=fake_db, shared_cache=shared_cache, shared_lock=shared_lock)
    sa.set_player_lock("L1", "2026", 10, 1, "p1", True, slot="PG", score=42.5)
    assert sa.get_week_locks("L1", "2026", 10) == {"1": {"p1": True}}
    assert sa.get_roster_locked_slots("L1", "2026", 10, 1) == {"p1": "PG"}
    assert sb.get_week_locks("L1", "2026", 10) == {}
    sa.set_roster_locks_batch("L1", "2026", 10, 1, [{"player_id": "p2", "locked": True, "slot": "UTIL"}])
    assert sa.get_week_locks("L1", "2026", 10) == {"1": {"p1": True, "p2": True}}
    sa.clear_roster_locks("L1", "2026", 10, roster_id=1)
    assert sa.get_week_locks("L1", "2026", 10) == {}
    assert "uid_a__L1_2026_10" not in fake_db.collections.get("lock_weeks", {})

    # End-to-end FastAPI auth middleware & per-user isolation
    tokens = {
        "tok_a": {"uid": "uid_a", "email": "admin@example.com", "email_verified": True, "name": "Alice"},
        "tok_b": {"uid": "uid_b", "email": "other@example.com", "email_verified": True, "name": "Bob"},
    }

    def _verifier(tok: str):
        if tok not in tokens:
            raise ValueError("invalid")
        return tokens[tok]

    clear_caches()
    fb_cfg = FirebaseRuntimeConfig(
        enabled=True,
        client_config=loaded.client_config,
        project_id="test-proj",
        firestore_database_id="lockin-db",
        admin_emails=frozenset({"admin@example.com"}),
    )
    api_db = _FakeFirestoreClient()
    app = create_app(firebase_config=fb_cfg, token_verifier=_verifier, firestore_client=api_db)
    client = TestClient(app)

    r_cfg = client.get("/api/auth/config")
    assert r_cfg.status_code == 200
    assert r_cfg.json()["enabled"] is True
    assert r_cfg.json()["firebaseConfig"]["projectId"] == "test-proj"

    # Unauthenticated & invalid token blocked on write/admin endpoints
    assert client.put("/api/locks", json={"roster_id": 1, "player_id": "p1", "locked": True}).status_code == 401
    assert client.put("/api/locks/batch", json={"roster_id": 1, "locks": []}).status_code == 401
    assert client.delete("/api/locks").status_code == 401
    assert client.post("/api/refresh").status_code == 401
    assert client.post("/api/backtest/run").status_code == 401
    assert client.put(
        "/api/locks",
        json={"roster_id": 1, "player_id": "p1", "locked": True},
        headers={"Authorization": "Bearer bad_tok"},
    ).status_code == 401
    assert client.get("/api/locks", headers={"Authorization": "Bearer bad_tok"}).status_code == 401

    # Non-admin user gets 403 on admin endpoints
    assert client.post("/api/refresh", headers={"Authorization": "Bearer tok_b"}).status_code == 403
    assert client.post("/api/backtest/run", headers={"Authorization": "Bearer tok_b"}).status_code == 403

    # User A saves a lock; User B sees empty locks; anonymous sees empty locks
    r_put_a = client.put(
        "/api/locks",
        json={"roster_id": 1, "player_id": "1613", "locked": True, "slot": "C"},
        headers={"Authorization": "Bearer tok_a"},
    )
    assert r_put_a.status_code == 200
    assert r_put_a.json()["locks_by_roster"]["1"]["1613"] is True

    r_get_a = client.get("/api/locks", headers={"Authorization": "Bearer tok_a"})
    r_get_b = client.get("/api/locks", headers={"Authorization": "Bearer tok_b"})
    r_get_anon = client.get("/api/locks")
    assert r_get_a.json()["locks_by_roster"] == {"1": {"1613": True}}
    assert r_get_b.json()["locks_by_roster"] == {}
    assert r_get_anon.json()["locks_by_roster"] == {}


def test_waiver_endpoint_cache_and_plotly_fallback(monkeypatch):
    import builtins
    from fastapi.testclient import TestClient
    import sleeper_lockin.web.server as srv
    from sleeper_lockin.config import load_config

    srv.clear_caches()
    calls = {"n": 0}
    orig_rank = srv.rank_waiver_targets

    def _counting_rank(*args, **kwargs):
        calls["n"] += 1
        return orig_rank(*args, **kwargs)

    monkeypatch.setattr(srv, "rank_waiver_targets", _counting_rank)
    app = srv.create_app()
    client = TestClient(app)

    # First call computes, second call hits TTL cache
    boot = client.get("/api/bootstrap").json()
    user = boot["selected_user"]
    my_rid = boot["my_team"]["roster_id"]
    r1 = client.get("/api/waivers", params={"user": user})
    assert r1.status_code == 200
    assert calls["n"] == 1
    r2 = client.get("/api/waivers", params={"user": user})
    assert r2.status_code == 200
    assert calls["n"] == 1

    # Lock mutation invalidates waivers cache (preserve live lock_states.json bytes)
    lock_path = load_config().lock_states_path
    orig_bytes = lock_path.read_bytes() if lock_path.exists() else None
    try:
        r_put = client.put("/api/locks", json={"roster_id": my_rid, "player_id": "999999", "locked": False})
        assert r_put.status_code == 200
        r3 = client.get("/api/waivers", params={"user": user})
        assert r3.status_code == 200
        assert calls["n"] == 2
    finally:
        if orig_bytes is not None:
            lock_path.write_bytes(orig_bytes)
        elif lock_path.exists():
            lock_path.unlink()
        srv.clear_caches()

    # Local plotly returns 200 JS
    r_plot = client.get("/static/plotly.min.js", follow_redirects=False)
    assert r_plot.status_code == 200

    # Missing plotly wheel falls back to CDN 302 redirect
    real_import = builtins.__import__

    def _no_plotly_import(name, *args, **kwargs):
        if name == "plotly":
            raise ImportError("simulated slim cloud container without plotly")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_plotly_import)
    r_cdn = client.get("/static/plotly.min.js", follow_redirects=False)
    assert r_cdn.status_code == 302
    assert r_cdn.headers["location"].startswith("https://cdn.plot.ly/")


def test_sleeper_leagues_endpoint_and_resolve_team_fallback(monkeypatch):
    from fastapi.testclient import TestClient
    import sleeper_lockin.web.server as srv
    from sleeper_lockin.cloud_auth import FirebaseRuntimeConfig
    from sleeper_lockin.data.sleeper import LeagueSnapshot, SleeperClient, TeamState

    srv.clear_caches()

    def _fake_get_user_nba_leagues(self, username: str, season=None):
        if username.strip().lower() == "unknown_user_xyz":
            raise ValueError(f"Sleeper user '{username}' not found.")
        return {
            "user_id": "42",
            "username": "friend_handle",
            "display_name": "FriendTeam",
            "season": str(season or "2026"),
            "leagues": [
                {
                    "league_id": "999000111",
                    "name": "Friend Lock-In League",
                    "season": "2026",
                    "total_rosters": 12,
                    "status": "in_season",
                    "is_lockin": True,
                }
            ],
        }

    monkeypatch.setattr(SleeperClient, "get_user_nba_leagues", _fake_get_user_nba_leagues)

    app = srv.create_app(firebase_config=FirebaseRuntimeConfig(enabled=False))
    client = TestClient(app)

    r_blank = client.get("/api/sleeper/leagues", params={"username": "   "})
    assert r_blank.status_code == 400

    r_miss = client.get("/api/sleeper/leagues", params={"username": "unknown_user_xyz"})
    assert r_miss.status_code == 404

    r_ok = client.get("/api/sleeper/leagues", params={"username": "friend_handle"})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["username"] == "friend_handle"
    assert body["leagues"][0]["league_id"] == "999000111"
    assert body["leagues"][0]["is_lockin"] is True

    # _resolve_team falls back cleanly when default username is absent in another user's league
    t1 = TeamState(1, "u1", "Alpha", 4, 2, 0, 510.0, 480.0, [], [], [], {}, 1, 0.0)
    t2 = TeamState(2, "u2", "Beta", 5, 1, 0, 550.0, 470.0, [], [], [], {}, 1, 0.0)
    snap = LeagueSnapshot(
        league_id="999000111",
        league_name="Friend League",
        season="2026",
        week=1,
        season_start_date="2026-10-20",
        playoff_week_start=21,
        playoff_teams=6,
        num_teams=2,
        roster_positions=["PG", "UTIL"],
        scoring_settings={},
        teams={1: t1, 2: t2},
        players_db={},
        rostered_ids=set(),
        free_agent_ids=[],
        injured_out_keys_by_team={},
    )
    assert srv._resolve_team(snap, "Alpha").roster_id == 1
    assert srv._resolve_team(snap, "jiraka").roster_id == 2


def test_slot_sharing_prevents_duplicate_player_locking_and_preserves_week_done():
    from sleeper_lockin.engine.lockin_dp import (
        PlayerWeekPlan,
        build_slot_sharing_context,
        simulate_optimal_slot_sharing,
    )

    n_sims = 600
    # 1. Superstar + scrub across 3 days with 2 slots [SF, PF]:
    #    Superstar cannot lock into BOTH SF and PF!
    plans_dup = {
        "star": PlayerWeekPlan(
            "star", "Super Star", "super star", "BOS", ("SF", "PF"), None, "SF", "UPCOMING", 0.0,
            [
                {"game_id": "g1", "date": "2026-12-28", "tipoff_utc": "2026-12-29T00:00:00Z", "mu": 35.0, "down_sd": 5.0, "up_sd": 5.0},
                {"game_id": "g2", "date": "2026-12-30", "tipoff_utc": "2026-12-31T00:00:00Z", "mu": 35.0, "down_sd": 5.0, "up_sd": 5.0},
                {"game_id": "g3", "date": "2027-01-01", "tipoff_utc": "2027-01-02T00:00:00Z", "mu": 35.0, "down_sd": 5.0, "up_sd": 5.0},
            ],
            40.0, None, None, None, None, None, "UPCOMING", np.full(n_sims, 40.0),
        ),
        "scrub": PlayerWeekPlan(
            "scrub", "Role Scrub", "role scrub", "ORL", ("SF", "PF"), None, "PF", "UPCOMING", 0.0,
            [
                {"game_id": "s1", "date": "2026-12-28", "tipoff_utc": "2026-12-29T00:00:00Z", "mu": 10.0, "down_sd": 3.0, "up_sd": 3.0},
                {"game_id": "s2", "date": "2026-12-30", "tipoff_utc": "2026-12-31T00:00:00Z", "mu": 10.0, "down_sd": 3.0, "up_sd": 3.0},
                {"game_id": "s3", "date": "2027-01-01", "tipoff_utc": "2027-01-02T00:00:00Z", "mu": 10.0, "down_sd": 3.0, "up_sd": 3.0},
            ],
            12.0, None, None, None, None, None, "UPCOMING", np.full(n_sims, 12.0),
        ),
        "ir_ghost": PlayerWeekPlan(
            "ir_ghost", "IR Ghost", "ir ghost", "NYK", ("SF", "PF"), None, "IR", "UPCOMING", 0.0,
            [
                {"game_id": "i1", "date": "2026-12-28", "tipoff_utc": "2026-12-29T00:00:00Z", "mu": 45.0, "down_sd": 5.0, "up_sd": 5.0},
            ],
            45.0, None, None, None, None, None, "UPCOMING", np.full(n_sims, 45.0),
        ),
    }
    ctx_dup = build_slot_sharing_context(plans_dup, game_shock_map=None, n_sims=n_sims, seed=101)
    assert ctx_dup is not None
    # IR-slot player must be excluded completely from build_slot_sharing_context
    assert "ir_ghost" not in ctx_dup["player_positions"]
    res_dup = simulate_optimal_slot_sharing(ctx_dup, ["SF", "PF"], 0.0, set())
    assert res_dup is not None
    assert float(np.mean(res_dup)) < 58.0

    # 2. WEEK_DONE starters (39.5 PG, 36.0 SF) + 1 Sunday player (20.0 UTIL) -> both single-wave & multi-wave preserve > 90.0
    plans_wd_single = {
        "wd_pg": PlayerWeekPlan(
            "wd_pg", "Done PG", "done pg", "TOR", ("PG",), None, "PG", "WEEK_DONE", 39.5,
            [], 39.5, None, None, None, None, None, "KEEP", np.full(n_sims, 39.5), can_lock_prior=True,
        ),
        "wd_sf": PlayerWeekPlan(
            "wd_sf", "Done SF", "done sf", "BOS", ("SF",), None, "SF", "WEEK_DONE", 36.0,
            [], 36.0, None, None, None, None, None, "KEEP", np.full(n_sims, 36.0), can_lock_prior=True,
        ),
        "sun_u": PlayerWeekPlan(
            "sun_u", "Sun Util", "sun util", "LAL", ("C",), None, "UTIL", "UPCOMING", 0.0,
            [{"game_id": "u1", "date": "2027-01-03", "tipoff_utc": "2027-01-04T00:00:00Z", "mu": 20.0, "down_sd": 4.0, "up_sd": 4.0}],
            20.0, None, None, None, None, None, "UPCOMING", np.full(n_sims, 20.0),
        ),
    }
    ctx_wd_single = build_slot_sharing_context(plans_wd_single, game_shock_map=None, n_sims=n_sims, seed=202)
    assert ctx_wd_single is not None
    res_wd_single = simulate_optimal_slot_sharing(ctx_wd_single, ["PG", "SF", "UTIL"], 0.0, set())
    assert res_wd_single is not None
    assert float(np.mean(res_wd_single)) > 90.0

    # Multi-wave Sunday with 2 staggered games
    plans_wd_multi = dict(plans_wd_single)
    plans_wd_multi["sun_u2"] = PlayerWeekPlan(
        "sun_u2", "Sun Late", "sun late", "GSW", ("C",), None, "BN", "UPCOMING", 0.0,
        [{"game_id": "u2", "date": "2027-01-03", "tipoff_utc": "2027-01-04T03:00:00Z", "mu": 19.0, "down_sd": 4.0, "up_sd": 4.0}],
        19.0, None, None, None, None, None, "UPCOMING", np.full(n_sims, 19.0),
    )
    ctx_wd_multi = build_slot_sharing_context(plans_wd_multi, game_shock_map=None, n_sims=n_sims, seed=203)
    assert ctx_wd_multi is not None
    res_wd_multi = simulate_optimal_slot_sharing(ctx_wd_multi, ["PG", "SF", "UTIL"], 0.0, set())
    assert res_wd_multi is not None
    assert float(np.mean(res_wd_multi)) > 90.0


def test_same_day_lag_preserves_earlier_locks_on_game_day_and_week_end():
    import pytest

    from sleeper_lockin.config import load_config
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.engine.lockin_dp import analyze_team_week
    from sleeper_lockin.model import LockInHybridModel

    cfg = load_config()
    if not cfg.model_path.exists():
        pytest.skip("model_v6 artifact not present")
    model = LockInHybridModel.load(cfg.model_path)

    nba_today = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=11)).tz_localize(None).normalize()
    d_m5 = (nba_today - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    d_m3 = (nba_today - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    d_m1 = (nba_today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    d_0 = nba_today.strftime("%Y-%m-%d")
    d_p1 = (nba_today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    players_db = {
        "melo": PlayerInfo("melo", "LaMelo Ball", "lamelo ball", "MIN", ("PG", "SG"), None, "ACT"),
    }
    hist_df = pd.DataFrame([
        {"game_id": "h0", "game_date": "2026-12-01", "season": 2026, "player_id": "melo", "player_name": "LaMelo Ball", "player_key": "lamelo ball", "team": "MIN", "opponent": "CHI", "home": 1.0, "minutes": 30, "pts": 22, "reb": 5, "ast": 7, "stl": 1, "blk": 0, "fg3m": 3, "tov": 2, "fgm": 8, "fga": 18, "ftm": 3, "fta": 4, "pos_bucket": "G", "starter": 1, "vegas_total": 224.0, "team_spread": -2.0},
    ])

    def _run_case(played_entries, rem_rows, sleeper_pts):
        team = TeamState(2, "u2", "jiraka", 5, 4, 0, 1200.0, 1100.0, ["melo"], ["melo"], [], {"melo": sleeper_pts}, 1, sleeper_pts)
        wk_sched = pd.DataFrame(
            [
                {"game_id": f"e_{i}", "game_date": pd.Timestamp(e["date"]), "team": "MIN", "opponent": e["opponent"], "home": 1.0, "completed": e["date"] < d_0, "is_nba_cup": False, "vegas_total": 224.0, "team_spread": -2.0}
                for i, e in enumerate(played_entries)
            ]
            + rem_rows
        )
        snap = LeagueSnapshot(
            league_id="L_LAG",
            league_name="Test",
            season="2026",
            week=10,
            season_start_date="2026-10-20",
            playoff_week_start=22,
            playoff_teams=6,
            num_teams=2,
            roster_positions=["PG", "BN"],
            scoring_settings={"pts": 0.5, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5, "ff": -2.0, "tf": -2.0},
            teams={2: team},
            players_db=players_db,
            rostered_ids={"melo"},
            free_agent_ids=[],
            injured_out_keys_by_team={},
            live_week=10,
            week_player_games={"melo": played_entries},
        )
        return analyze_team_week(team, snap, hist_df, wk_sched, model, n_sims=800, seed=42)["plans"]["melo"]

    # 1. 4-game week [36.5, 13.0, 23.0, 3.0] with game 4 today and sleeper_pts=36.5:
    four_g = [
        {"game_id": "s1", "date": d_m5, "team": "MIN", "opponent": "DAL", "fpts": 36.5, "ff": 0.0, "tf": 0.0},
        {"game_id": "s2", "date": d_m3, "team": "MIN", "opponent": "HOU", "fpts": 13.0, "ff": 0.0, "tf": 0.0},
        {"game_id": "s3", "date": d_m1, "team": "MIN", "opponent": "DEN", "fpts": 23.0, "ff": 0.0, "tf": 0.0},
        {"game_id": "s4", "date": d_0, "team": "MIN", "opponent": "LAL", "fpts": 3.0, "ff": 0.0, "tf": 0.0},
    ]
    p_4g_open = _run_case(
        four_g,
        [{"game_id": "efut", "game_date": pd.Timestamp(d_p1), "team": "MIN", "opponent": "PHX", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 225.0, "team_spread": -1.0}],
        36.5,
    )
    assert p_4g_open.status == "LOCKED_EARLIER"
    assert p_4g_open.sleeper_score == 36.5

    p_4g_final = _run_case(four_g, [], 36.5)
    assert p_4g_final.status == "FINAL"
    assert p_4g_final.sleeper_score == 36.5

    # 2. 2-game week on Sunday night [23.0, 12.0] with game 2 today, sleeper_pts=23.0, no remaining games
    two_g_sun = [
        {"game_id": "s1", "date": d_m3, "team": "MIN", "opponent": "HOU", "fpts": 23.0, "ff": 0.0, "tf": 0.0},
        {"game_id": "s2", "date": d_0, "team": "MIN", "opponent": "LAL", "fpts": 12.0, "ff": 0.0, "tf": 0.0},
    ]
    p_2g_final = _run_case(two_g_sun, [], 23.0)
    assert p_2g_final.status == "FINAL"
    assert p_2g_final.sleeper_score == 23.0

    # 3. 2-game week mid-week [36.0, 25.0] with game 2 today, sleeper_pts=36.0, 1 game remaining
    two_g_mid = [
        {"game_id": "s1", "date": d_m3, "team": "MIN", "opponent": "HOU", "fpts": 36.0, "ff": 0.0, "tf": 0.0},
        {"game_id": "s2", "date": d_0, "team": "MIN", "opponent": "LAL", "fpts": 25.0, "ff": 0.0, "tf": 0.0},
    ]
    p_2g_mid = _run_case(
        two_g_mid,
        [{"game_id": "efut", "game_date": pd.Timestamp(d_p1), "team": "MIN", "opponent": "PHX", "home": 1.0, "completed": False, "is_nba_cup": False, "vegas_total": 225.0, "team_spread": -1.0}],
        36.0,
    )
    assert p_2g_mid.status == "PLAYED_OPEN"
    assert p_2g_mid.sleeper_score == 36.0


def test_daily_snapshot_store_immutability_and_orientation(tmp_path):
    from sleeper_lockin.snapshot_store import DailySnapshotStore, capture_trajectory_snapshots

    store = DailySnapshotStore(tmp_path / "daily_snapshots.json")

    # Start frozen persists and refuses overwrite without force
    assert store.record_day_snapshot(
        "L1", "2026", 11, 2, 5, "start",
        {
            "label": "Start",
            "phase": "start",
            "win_prob": 0.62,
            "remaining_sd": 26.0,
            "proj_a": 240.0,
            "proj_b": 230.0,
            "proj_margin": 10.0,
            "snapshot_kind": "start_frozen",
        },
    ) is True
    assert store.record_day_snapshot(
        "L1", "2026", 11, 2, 5, "start",
        {"label": "Start", "phase": "start", "win_prob": 0.91, "snapshot_kind": "start_frozen"},
    ) is False

    # Backfill can be upgraded by eod_frozen, then eod_frozen refuses downgrade or overwrite
    assert store.record_day_snapshot(
        "L1", "2026", 11, 2, 5, "2026-12-28",
        {
            "label": "Mon 12/28",
            "phase": "past",
            "win_prob": 0.68,
            "remaining_sd": 22.0,
            "proj_a": 245.0,
            "proj_b": 231.0,
            "proj_margin": 14.0,
            "day_pts_a": 5.0,
            "day_pts_b": 1.0,
            "contributors": [{"player_name": "Star A", "sign": 1.0, "win_pct_delta": 6.0}],
            "highlight": {"player_name": "Star A", "sign": 1.0, "win_pct_delta": 6.0},
            "other_players": {"count": 1, "names": ["Role"], "win_pct_delta": -0.5},
            "snapshot_kind": "backfill_frozen",
        },
    ) is True
    assert store.record_day_snapshot(
        "L1", "2026", 11, 2, 5, "2026-12-28",
        {
            "label": "Mon 12/28",
            "phase": "past",
            "win_prob": 0.71,
            "remaining_sd": 21.0,
            "proj_a": 248.0,
            "proj_b": 230.0,
            "proj_margin": 18.0,
            "day_pts_a": 8.0,
            "day_pts_b": 0.0,
            "contributors": [{"player_name": "Star A", "sign": 1.0, "win_pct_delta": 9.0}],
            "highlight": {"player_name": "Star A", "sign": 1.0, "win_pct_delta": 9.0},
            "other_players": {"count": 1, "names": ["Role"], "win_pct_delta": -1.0},
            "snapshot_kind": "eod_frozen",
        },
    ) is True
    assert store.record_day_snapshot(
        "L1", "2026", 11, 2, 5, "2026-12-28",
        {"label": "Mon 12/28", "phase": "past", "win_prob": 0.50, "snapshot_kind": "backfill_frozen"},
    ) is False
    assert store.record_day_snapshot(
        "L1", "2026", 11, 2, 5, "2026-12-28",
        {"label": "Mon 12/28", "phase": "past", "win_prob": 0.55, "snapshot_kind": "eod_frozen"},
    ) is False

    # Reading from flipped perspective (5 vs 2) mirrors probabilities, scores, and deltas
    flipped = store.get_matchup_snapshots("L1", "2026", 11, 5, 2)
    assert flipped["start"]["win_prob"] == 0.38
    assert flipped["start"]["proj_a"] == 230.0
    assert flipped["start"]["proj_b"] == 240.0
    assert flipped["start"]["proj_margin"] == -10.0

    mon_f = flipped["2026-12-28"]
    assert mon_f["win_prob"] == 0.29
    assert mon_f["snapshot_kind"] == "eod_frozen"
    assert mon_f["day_pts_a"] == 0.0 and mon_f["day_pts_b"] == 8.0
    assert mon_f["contributors"][0]["sign"] == -1.0
    assert mon_f["contributors"][0]["win_pct_delta"] == -9.0
    assert mon_f["other_players"]["win_pct_delta"] == 1.0

    # capture_trajectory_snapshots captures true EOD state from `now` when latest past day <= cutoff
    traj_sample = {
        "points": [
            {"key": "start", "label": "Start", "phase": "start", "win_prob": 0.52, "remaining_sd": 25.0, "proj_a": 230.0, "proj_b": 228.0, "proj_margin": 2.0, "is_snapshot": False},
            {"key": "2026-12-29", "label": "Tue 12/29", "phase": "past", "win_prob": 0.60, "remaining_sd": 20.0, "proj_a": 235.0, "proj_b": 226.0, "proj_margin": 9.0, "day_pts_a": 5.0, "day_pts_b": -2.0, "contributors": [], "is_snapshot": False},
            {"key": "now", "label": "Now", "phase": "now", "win_prob": 0.64, "remaining_sd": 18.0, "proj_a": 238.0, "proj_b": 225.0, "proj_margin": 13.0, "is_snapshot": False},
        ]
    }
    now_et = pd.Timestamp("2026-12-30 10:00:00", tz="America/New_York")
    rec_cnt = capture_trajectory_snapshots(store, "L1", "2026", 11, 2, 5, traj_sample, now_et=now_et)
    assert rec_cnt == 1  # start already frozen; Tue 12/29 captured as eod_frozen
    snaps = store.get_matchup_snapshots("L1", "2026", 11, 2, 5)
    assert snaps["2026-12-29"]["snapshot_kind"] == "eod_frozen"
    assert snaps["2026-12-29"]["win_prob"] == 0.64
    assert snaps["2026-12-29"]["proj_a"] == 238.0


def test_trajectory_snapshot_overlay_and_variance_stability():
    import pytest
    from sleeper_lockin.engine.lockin_dp import compute_weekly_win_trajectory

    def _mk_plan(pid, name, slot, status, score, played, rem, draws):
        return PlayerWeekPlan(
            player_id=pid,
            player_name=name,
            player_key=name.lower(),
            team="BOS",
            positions=("PG",),
            injury_status=None,
            slot=slot,
            status=status,
            sleeper_score=score,
            played_games=played,
            remaining_games=rem,
            ev_total=float(np.mean(draws)),
            ev_cutoff_next=None,
            win_opt_cutoff=None,
            p_win_lock=None,
            p_win_pass=None,
            win_prob_delta=None,
            recommendation="LOCKED" if status == "LOCKED_USER" else "PASS",
            draws=np.asarray(draws, dtype=float),
        )

    rng = np.random.default_rng(7)
    wk_sched = pd.DataFrame([
        {"game_date": pd.Timestamp("2026-12-28")},
        {"game_date": pd.Timestamp("2026-12-29")},
        {"game_date": pd.Timestamp("2026-12-31")},
    ])
    hist_df = pd.DataFrame([
        {"game_date": pd.Timestamp("2026-12-20"), "player_key": "p1", "pts": 20, "reb": 5, "ast": 5, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
        {"game_date": pd.Timestamp("2026-12-20"), "player_key": "o1", "pts": 20, "reb": 5, "ast": 5, "stl": 0, "blk": 0, "fg3m": 0, "tov": 0},
    ])
    scoring = {"pts": 1.0, "reb": 0.0, "ast": 0.0, "stl": 0.0, "blk": 0.0, "to": 0.0, "tpm": 0.0}

    # Same current margin (+8 pts), early week (sd_now=20) vs late week (sd_now=2)
    my_wide = {"p1": _mk_plan("p1", "P1", "PG", "PLAYED_OPEN", 28.0, [{"date": "2026-12-28", "fpts": 28.0}], [{"date": "2026-12-31", "mu": 28.0, "down_sd": 8.0, "up_sd": 8.0}], 108.0 + rng.normal(0, 14.0, 2000))}
    opp_wide = {"o1": _mk_plan("o1", "O1", "PG", "UPCOMING", 0.0, [{"date": "2026-12-28", "fpts": 20.0}], [{"date": "2026-12-31", "mu": 20.0, "down_sd": 8.0, "up_sd": 8.0}], 100.0 + rng.normal(0, 14.0, 2000))}

    my_tight = {"p1": _mk_plan("p1", "P1", "PG", "LOCKED_USER", 28.0, [{"date": "2026-12-28", "fpts": 28.0}], [], 108.0 + rng.normal(0, 1.4, 2000))}
    opp_tight = {"o1": _mk_plan("o1", "O1", "PG", "LOCKED_USER", 20.0, [{"date": "2026-12-28", "fpts": 20.0}], [], 100.0 + rng.normal(0, 1.4, 2000))}

    traj_wide = compute_weekly_win_trajectory({"total_draws": my_wide["p1"].draws, "plans": my_wide}, {"total_draws": opp_wide["o1"].draws, "plans": opp_wide}, hist_df, wk_sched, scoring)
    traj_tight = compute_weekly_win_trajectory({"total_draws": my_tight["p1"].draws, "plans": my_tight}, {"total_draws": opp_tight["o1"].draws, "plans": opp_tight}, hist_df, wk_sched, scoring)

    start_tight = next(p for p in traj_tight["points"] if p["key"] == "start")
    # Without snapshots, variance-consistent fallback keeps start Win% reasonable (NOT collapsing to 99%/1%)
    assert 0.25 < start_tight["win_prob"] < 0.75
    assert start_tight["is_snapshot"] is False
    assert start_tight["snapshot_kind"] == "estimated"

    # With frozen snapshots, exact historical values are returned and deltas reconcile
    saved = {
        "start": {"win_prob": 0.54, "remaining_sd": 26.0, "proj_a": 100.0, "proj_b": 99.0, "proj_margin": 1.0, "snapshot_kind": "start_frozen", "recorded_at_utc": "2026-12-28T11:00:00Z"},
        "2026-12-28": {"win_prob": 0.72, "remaining_sd": 19.0, "proj_a": 108.0, "proj_b": 100.0, "proj_margin": 8.0, "snapshot_kind": "eod_frozen", "recorded_at_utc": "2026-12-29T11:00:00Z"},
    }
    traj_frozen = compute_weekly_win_trajectory(
        {"total_draws": my_tight["p1"].draws, "plans": my_tight},
        {"total_draws": opp_tight["o1"].draws, "plans": opp_tight},
        hist_df, wk_sched, scoring,
        saved_snapshots=saved,
    )
    by_k = {p["key"]: p for p in traj_frozen["points"]}
    assert traj_frozen["snapshot_days"] == 2
    assert by_k["start"]["win_prob"] == 0.54
    assert by_k["start"]["is_snapshot"] is True
    assert by_k["2026-12-28"]["win_prob"] == 0.72
    assert by_k["2026-12-28"]["is_snapshot"] is True
    assert by_k["2026-12-28"]["day_delta_pct"] == pytest.approx(18.0, abs=0.1)
    assert by_k["now"]["day_delta_pct"] == pytest.approx((by_k["now"]["win_prob"] - 0.72) * 100.0, abs=0.1)
    assert traj_wide["current_win_prob"] != traj_tight["current_win_prob"]


def test_swr_cache_and_revalidate_endpoint(monkeypatch, tmp_path):
    import time
    from fastapi.testclient import TestClient
    from sleeper_lockin.snapshot_store import PrecomputedCacheStore
    from sleeper_lockin.web import server as srv

    srv.clear_caches()
    with srv._REVALIDATE_COOLDOWN_LOCK:
        srv._REVALIDATE_COOLDOWN.clear()

    # 1. Persistent warm cache hydration + stale_revalidating detection
    pstore = PrecomputedCacheStore(tmp_path / "warm_cache.json")
    pstore.set("unit_swr_item", {"v": 1}, lock_fp="fp1")
    val_fresh, meta_fresh = srv._cached_swr(
        ("matchup_resp", "unit_swr_fresh"),
        300.0,
        86400.0,
        lambda: {"v": 2},
        persistent_store=pstore,
        persistent_id="unit_swr_item",
        lock_fp="fp1",
        allow_bg_thread=False,
    )
    assert val_fresh == {"v": 1}
    assert meta_fresh["status"] == "warm_fresh"
    assert meta_fresh["needs_revalidate"] is False

    # Expire fresh TTL in memory while staying inside stale TTL
    mem_k = ("matchup_resp", "unit_swr_stale")
    with srv._CACHE_LOCK:
        srv._CACHE_STORE[mem_k] = (time.monotonic() - 1000.0, {"v": 10})
        srv._CACHE_TIMESTAMPS[mem_k] = (time.time() - 1000.0, pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d"))
    val_stale, meta_stale = srv._cached_swr(
        mem_k,
        60.0,
        86400.0,
        lambda: {"v": 99},
        allow_bg_thread=False,
    )
    assert val_stale == {"v": 10}
    assert meta_stale["status"] == "stale_revalidating"
    assert meta_stale["needs_revalidate"] is True

    # 2. POST /api/cache/revalidate refreshes and honors cooldown
    class _FakeTeam:
        def __init__(self, rid, name):
            self.roster_id = rid
            self.display_name = name
            self.wins = 1
            self.losses = 0
            self.fpts = 100.0
            self.players = []
            self.starters = []
            self.reserve = []
            self.players_points = {}

    class _FakeSnap:
        league_id = "L99"
        league_name = "Test"
        season = "2026"
        week = 11
        live_week = 11
        season_start_date = "2026-10-20"
        playoff_week_start = 22
        playoff_teams = 6
        num_teams = 2
        roster_positions = ["PG", "BN"]
        scoring_settings = {"pts": 1.0}
        teams = {1: _FakeTeam(1, "me"), 2: _FakeTeam(2, "opp")}
        players_db = {}

        def find_opponent(self, rid):
            return self.teams[2] if rid == 1 else self.teams[1]

    fake_snap = _FakeSnap()
    fake_matchup = {
        "my": {"mean": 100.0, "sd": 10.0, "p10": 85.0, "p90": 115.0, "total_draws": np.full(10, 100.0), "starter_ids": [], "bench_ids": [], "plans": {}, "open_pass_draws": {}, "open_pass_ev": {}},
        "opp": {"mean": 95.0, "sd": 10.0, "p10": 80.0, "p90": 110.0, "total_draws": np.full(10, 95.0), "starter_ids": [], "bench_ids": [], "plans": {}, "open_pass_draws": {}, "open_pass_ev": {}},
        "win_prob": 0.65,
        "win_prob_low": 0.58,
        "win_prob_high": 0.72,
        "margin_mean": 5.0,
        "margin_sd": 14.1,
        "decisions": [],
        "holistic_plans": [],
        "holistic_meta": {},
        "win_trajectory": {"snapshot_days": 1, "points": []},
    }
    monkeypatch.setattr(srv, "_load_snapshot_bundles", lambda cfg, wk: (fake_snap, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "2027-03-01", "2027-03-21"))
    monkeypatch.setattr(srv, "_compute_matchup_object", lambda *a, **kw: (fake_snap, pd.DataFrame(), fake_snap.teams[1], fake_snap.teams[2], fake_matchup, {}, {}, {}, {}))
    monkeypatch.setattr(srv, "_get_warm_cache_store", lambda cfg, firebase_cfg=None: pstore)

    client = TestClient(srv.create_app(firebase_config=srv.FirebaseRuntimeConfig(enabled=False)))
    r1 = client.post("/api/cache/revalidate", json={"league_id": "L99", "week": 11, "user": "me"})
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["status"] == "ok" and b1["refreshed"] is True and b1["week"] == 11

    r2 = client.post("/api/cache/revalidate", json={"league_id": "L99", "week": 11, "user": "me"})
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["status"] == "cooldown" and b2["refreshed"] is False


def test_open_pass_stats_prob_beat_current_and_api_fields(monkeypatch):
    import numpy as np
    import pandas as pd
    from fastapi.testclient import TestClient
    import sleeper_lockin.web.server as srv
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.engine.lockin_dp import analyze_matchup

    def _make_snap(mon_pts: float) -> LeagueSnapshot:
        players_db = {
            "p1": PlayerInfo(
                player_id="p1",
                full_name="Test Guard",
                player_key="test guard",
                team="BOS",
                fantasy_positions=("PG", "G", "UTIL"),
                injury_status="Healthy",
                status="Active",
            ),
            "p2": PlayerInfo(
                player_id="p2",
                full_name="Opp Guard",
                player_key="opp guard",
                team="LAL",
                fantasy_positions=("PG", "G", "UTIL"),
                injury_status="Healthy",
                status="Active",
            ),
        }
        t1 = TeamState(
            roster_id=1,
            owner_id="u1",
            display_name="Me",
            wins=1,
            losses=0,
            ties=0,
            fpts=100.0,
            fpts_against=80.0,
            players=["p1"],
            starters=["p1"],
            reserve=[],
            players_points={"p1": mon_pts},
            matchup_id=1,
            points=mon_pts,
        )
        t2 = TeamState(
            roster_id=2,
            owner_id="u2",
            display_name="Opp",
            wins=0,
            losses=1,
            ties=0,
            fpts=80.0,
            fpts_against=100.0,
            players=["p2"],
            starters=["p2"],
            reserve=[],
            players_points={"p2": 20.0},
            matchup_id=1,
            points=20.0,
        )
        return LeagueSnapshot(
            league_id="L_BEAT",
            league_name="Beat Test League",
            season="2026",
            week=11,
            season_start_date="2026-10-20",
            playoff_week_start=20,
            playoff_teams=4,
            num_teams=2,
            roster_positions=["PG"],
            scoring_settings={"pts": 1.0, "reb": 1.0, "ast": 1.5},
            teams={1: t1, 2: t2},
            players_db=players_db,
            rostered_ids={"p1", "p2"},
            free_agent_ids=[],
            injured_out_keys_by_team={},
            live_week=11,
            week_player_games={
                "p1": [
                    {"game_id": "sg1", "date": "2026-12-28", "team": "BOS", "opponent": "MIA", "fpts": 18.0},
                    {"game_id": "sg2", "date": "2026-12-29", "team": "BOS", "opponent": "NYK", "fpts": mon_pts},
                ],
                "p2": [
                    {"game_id": "sg3", "date": "2026-12-28", "team": "LAL", "opponent": "PHX", "fpts": 20.0},
                ],
            },
        )

    sched = pd.DataFrame(
        [
            {"game_id": "sg1", "game_date": "2026-12-28", "home_team": "BOS", "away_team": "MIA", "completed": True, "vegas_total": 225.0, "home_spread": -3.0},
            {"game_id": "sg2", "game_date": "2026-12-29", "home_team": "NYK", "away_team": "BOS", "completed": True, "vegas_total": 224.0, "home_spread": -1.0},
            {"game_id": "sg3", "game_date": "2026-12-28", "home_team": "LAL", "away_team": "PHX", "completed": True, "vegas_total": 230.0, "home_spread": -2.0},
            {"game_id": "g_p1_1", "game_date": "2027-01-01", "home_team": "BOS", "away_team": "CLE", "completed": False, "vegas_total": 225.0, "home_spread": -2.0},
            {"game_id": "g_p1_2", "game_date": "2027-01-03", "home_team": "MIL", "away_team": "BOS", "completed": False, "vegas_total": 228.0, "home_spread": -1.0},
            {"game_id": "g_p2_1", "game_date": "2027-01-02", "home_team": "LAL", "away_team": "GSW", "completed": False, "vegas_total": 230.0, "home_spread": -1.0},
        ]
    )

    class _FakeModel:
        def predict(self, df):
            out = df.copy()
            out["pred_fpts"] = 25.0
            out["pred_down_sd"] = 6.0
            out["pred_up_sd"] = 7.0
            out["pred_q16"] = 19.0
            out["pred_q84"] = 32.0
            out["pred_minutes"] = 32.0
            return out

    import sleeper_lockin.engine.lockin_dp as ldp

    monkeypatch.setattr(
        ldp,
        "_predict_player_games",
        lambda pids, snap, hist, rem_sched, model: {
            "test guard": [
                {"game_id": "g_p1_1", "date": "2027-01-01", "label": "Fri vs CLE", "mu": 25.0, "down_sd": 6.0, "up_sd": 7.0, "q16": 19.0, "q84": 32.0, "pred_minutes": 32.0, "vegas_total": 225.0, "implied_team_total": 113.5, "p_play": 1.0, "is_b2b": 0.0, "early_exit_rate": 0.02},
                {"game_id": "g_p1_2", "date": "2027-01-03", "label": "Sun @ MIL", "mu": 24.0, "down_sd": 6.0, "up_sd": 7.0, "q16": 18.0, "q84": 31.0, "pred_minutes": 31.0, "vegas_total": 228.0, "implied_team_total": 113.5, "p_play": 1.0, "is_b2b": 0.0, "early_exit_rate": 0.02},
            ],
            "opp guard": [
                {"game_id": "g_p2_1", "date": "2027-01-02", "label": "Sat vs GSW", "mu": 24.0, "down_sd": 6.0, "up_sd": 7.0, "q16": 18.0, "q84": 31.0, "pred_minutes": 31.0, "vegas_total": 230.0, "implied_team_total": 115.5, "p_play": 1.0, "is_b2b": 0.0, "early_exit_rate": 0.02},
            ],
        },
    )

    hist_df = pd.DataFrame(
        [
            {"game_id": "sg1", "game_date": "2026-12-28", "season": 2026, "player_id": "p1", "player_name": "Test Guard", "player_key": "test guard", "team": "BOS", "opponent": "MIA", "home": 1.0, "minutes": 30.0, "pts": 18.0, "reb": 0.0, "ast": 0.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0},
            {"game_id": "sg3", "game_date": "2026-12-28", "season": 2026, "player_id": "p2", "player_name": "Opp Guard", "player_key": "opp guard", "team": "LAL", "opponent": "PHX", "home": 1.0, "minutes": 30.0, "pts": 20.0, "reb": 0.0, "ast": 0.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0},
        ]
    )

    snap_low = _make_snap(20.0)
    res_low = analyze_matchup(snap_low.teams[1], snap_low.teams[2], snap_low, hist_df, sched, _FakeModel(), n_sims=4000, seed=42, slot_sims=200)
    snap_hi = _make_snap(40.0)
    res_hi = analyze_matchup(snap_hi.teams[1], snap_hi.teams[2], snap_hi, hist_df, sched, _FakeModel(), n_sims=4000, seed=42, slot_sims=200)

    # open_pass_draws is cleared for memory trimming, while open_pass_stats survives
    assert res_low["my"]["open_pass_draws"] == {}
    st_low = res_low["my"]["open_pass_stats"]["p1"]
    st_hi = res_hi["my"]["open_pass_stats"]["p1"]
    assert st_low["pass_ev_range"] and "–" in st_low["pass_ev_range"]
    assert st_low["pass_ev"] > 0 and st_low["pass_p10"] <= st_low["pass_p50"] <= st_low["pass_p90"]
    assert 0.0 <= st_hi["prob_beat_current_pct"] < st_low["prob_beat_current_pct"] <= 100.0
    pg_low = res_low["my"]["plans"]["p1"].played_games
    assert len(pg_low) == 2 and pg_low[0]["prob_beat_pct"] > pg_low[1]["prob_beat_pct"]
    assert res_low["decisions"][0]["prob_beat_current_pct"] == st_low["prob_beat_current_pct"]
    assert res_low["decisions"][0]["pass_ev_range"] == st_low["pass_ev_range"]

    # Verify /api/matchup exposes pass_ev, pass_ev_range, pass_p50, and prob_beat_current_pct
    srv.clear_caches()
    monkeypatch.setattr(srv, "_load_snapshot_bundles", lambda cfg, wk: (snap_low, hist_df, sched, pd.DataFrame(), "2026-12-28", "2027-01-03"))
    monkeypatch.setattr(srv, "_compute_matchup_object", lambda *a, **kw: (snap_low, hist_df, snap_low.teams[1], snap_low.teams[2], res_low, {}, {}, {}, {}))
    monkeypatch.setattr(srv, "_get_warm_cache_store", lambda cfg, firebase_cfg=None: None)
    client = TestClient(srv.create_app(firebase_config=srv.FirebaseRuntimeConfig(enabled=False)))
    r = client.post("/api/matchup", json={"league_id": "L_BEAT", "week": 11, "user": "u1"})
    assert r.status_code == 200
    body = r.json()
    p1_row = next(row for row in body["my_lock_rows"] if row["player_id"] == "p1")
    assert p1_row["prob_beat_current_pct"] == st_low["prob_beat_current_pct"]
    assert p1_row["pass_ev_range"] == st_low["pass_ev_range"]
    assert p1_row["pass_ev"] == st_low["pass_ev"]
    assert p1_row["pass_p50"] == st_low["pass_p50"]
    assert p1_row["played_games"][0]["prob_beat_pct"] > p1_row["played_games"][1]["prob_beat_pct"]


def test_cloud_auth_revocation_fallback_and_structured_error_logging(monkeypatch, caplog):
    import logging
    import sys
    import types
    from fastapi.testclient import TestClient
    from sleeper_lockin.cloud_auth import FirebaseRuntimeConfig, verify_bearer_token_detailed
    import sleeper_lockin.web.server as srv

    cfg = FirebaseRuntimeConfig(
        enabled=True,
        client_config={"apiKey": "k", "projectId": "proj"},
        project_id="proj",
        firestore_database_id="db",
        admin_emails=frozenset({"admin@example.com"}),
    )

    class _RevokedIdTokenError(Exception):
        pass

    class _ExpiredIdTokenError(Exception):
        pass

    class _InvalidIdTokenError(Exception):
        pass

    class _UserDisabledError(Exception):
        pass

    fake_fb_auth = types.ModuleType("firebase_admin.auth")
    fake_fb_auth.RevokedIdTokenError = _RevokedIdTokenError
    fake_fb_auth.ExpiredIdTokenError = _ExpiredIdTokenError
    fake_fb_auth.InvalidIdTokenError = _InvalidIdTokenError
    fake_fb_auth.UserDisabledError = _UserDisabledError
    fake_fb_pkg = types.ModuleType("firebase_admin")
    fake_fb_pkg.auth = fake_fb_auth

    monkeypatch.setitem(sys.modules, "firebase_admin", fake_fb_pkg)
    monkeypatch.setitem(sys.modules, "firebase_admin.auth", fake_fb_auth)
    monkeypatch.setattr("sleeper_lockin.cloud_auth.get_firebase_admin_app", lambda _c: object())

    calls = []

    def _backend_fail_on_revoked(token, app=None, check_revoked=False, clock_skew_seconds=0):
        calls.append((check_revoked, clock_skew_seconds))
        if check_revoked:
            raise RuntimeError("403 PERMISSION_DENIED on accounts:lookup")
        return {"uid": "uid_ok", "email": "admin@example.com", "email_verified": True}

    fake_fb_auth.verify_id_token = _backend_fail_on_revoked
    with caplog.at_level(logging.WARNING, logger="sleeper_lockin.auth"):
        res_fb = verify_bearer_token_detailed("Bearer super_secret_token_123", cfg, check_revoked=True)
    assert res_fb.user is not None and res_fb.user.uid == "uid_ok"
    assert res_fb.fallback_used is True
    assert calls == [(True, 30), (False, 30)]
    assert "super_secret_token_123" not in caplog.text

    # Definitive token errors must NOT fall back
    for exc_cls, expected_code in (
        (_RevokedIdTokenError, "token_revoked"),
        (_ExpiredIdTokenError, "token_expired"),
        (_InvalidIdTokenError, "token_invalid"),
    ):
        def _definitive_fail(token, app=None, check_revoked=False, clock_skew_seconds=0, _c=exc_cls):
            raise _c("rejected")

        fake_fb_auth.verify_id_token = _definitive_fail
        res_rej = verify_bearer_token_detailed("Bearer bad_secret_tok", cfg, check_revoked=True)
        assert res_rej.user is None
        assert res_rej.error_code == expected_code
        assert res_rej.fallback_used is False

    # Middleware X-Request-ID, structured error ring buffer, and admin-only /api/debug/errors
    with srv._RECENT_ERRORS_LOCK:
        srv._RECENT_ERRORS.clear()

    tokens = {
        "tok_admin": {"uid": "ua", "email": "admin@example.com", "email_verified": True},
        "tok_user": {"uid": "ub", "email": "user@example.com", "email_verified": True},
    }

    def _tok_verifier(tok: str):
        if tok not in tokens:
            raise ValueError("bad sig")
        return tokens[tok]

    app = srv.create_app(firebase_config=cfg, token_verifier=_tok_verifier)
    client = TestClient(app)

    r_unauth = client.post("/api/refresh")
    assert r_unauth.status_code == 401
    req_id_1 = r_unauth.headers.get("X-Request-ID")
    assert req_id_1 and r_unauth.json()["request_id"] == req_id_1

    r_bad = client.post("/api/refresh", headers={"Authorization": "Bearer secret_invalid_xyz"})
    assert r_bad.status_code == 401
    req_id_2 = r_bad.headers.get("X-Request-ID")
    assert req_id_2 and r_bad.json()["request_id"] == req_id_2

    assert client.get("/api/debug/errors").status_code == 401
    assert client.get("/api/debug/errors", headers={"Authorization": "Bearer tok_user"}).status_code == 403

    r_dbg = client.get("/api/debug/errors?limit=20", headers={"Authorization": "Bearer tok_admin"})
    assert r_dbg.status_code == 200
    dbg = r_dbg.json()
    assert dbg["count"] >= 4
    ids = {e.get("request_id") for e in dbg["errors"]}
    assert req_id_1 in ids and req_id_2 in ids
    codes = {e.get("auth_error_code") for e in dbg["errors"]}
    assert "missing_header" in codes and "verifier_rejected" in codes
    assert "secret_invalid_xyz" not in r_dbg.text


def test_weekly_recap_engine_and_api_endpoint(monkeypatch):
    import json
    import pandas as pd
    from fastapi.testclient import TestClient
    import sleeper_lockin.web.server as srv
    from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
    from sleeper_lockin.engine.weekly_recap import build_weekly_recap

    pdb = {
        "p_star": PlayerInfo("p_star", "Alpha Star", "alpha star", "BOS", ("PG", "G", "UTIL"), None, "ACT"),
        "p_bust": PlayerInfo("p_bust", "Cold Guard", "cold guard", "NYK", ("SG", "G", "UTIL"), None, "ACT"),
        "p_bench": PlayerInfo("p_bench", "Bench Boom", "bench boom", "LAL", ("PG", "G", "UTIL"), None, "ACT"),
        "p_opp": PlayerInfo("p_opp", "Beta Big", "beta big", "DEN", ("C", "UTIL"), None, "ACT"),
        "p_fa": PlayerInfo("p_fa", "Waiver Spark", "waiver spark", "MIA", ("SF", "F", "UTIL"), None, "ACT"),
    }
    t1 = TeamState(1, "u1", "TeamOne", 5, 4, 0, 1500.0, 1400.0, ["p_star", "p_bust", "p_bench"], ["p_star", "p_bust"], [], {"p_star": 42.0, "p_bust": 6.0, "p_bench": 36.0}, 1, 48.0)
    t2 = TeamState(2, "u2", "TeamTwo", 4, 5, 0, 1420.0, 1480.0, ["p_opp"], ["p_opp"], [], {"p_opp": 30.0}, 1, 30.0)
    snap = LeagueSnapshot(
        league_id="L_RC",
        league_name="Recap Test League",
        season="2026",
        week=5,
        season_start_date="2026-10-20",
        playoff_week_start=20,
        playoff_teams=4,
        num_teams=2,
        roster_positions=["PG", "C", "BN"],
        scoring_settings={"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0, "to": -1.0, "tpm": 0.5, "dd": 0.0, "td": 0.0, "bonus_pt_40p": 0.0, "bonus_pt_50p": 0.0},
        teams={1: t1, 2: t2},
        players_db=pdb,
        rostered_ids={"p_star", "p_bust", "p_bench", "p_opp"},
        free_agent_ids=["p_fa"],
        injured_out_keys_by_team={},
        live_week=6,
    )

    # Prior weeks (Wk 1-4) strictly before Wk 5 (2026-11-16..2026-11-22)
    rows = []
    for d in ("2026-10-26", "2026-11-02", "2026-11-09", "2026-11-12"):
        rows.append({"game_id": f"s_{d}", "game_date": d, "season": 2026, "player_id": "p_star", "player_name": "Alpha Star", "player_key": "alpha star", "team": "BOS", "opponent": "MIA", "home": 1.0, "minutes": 32.0, "pts": 20.0, "reb": 5.0, "ast": 5.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0})
        rows.append({"game_id": f"b_{d}", "game_date": d, "season": 2026, "player_id": "p_bust", "player_name": "Cold Guard", "player_key": "cold guard", "team": "NYK", "opponent": "DET", "home": 1.0, "minutes": 30.0, "pts": 18.0, "reb": 2.0, "ast": 2.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0})
        rows.append({"game_id": f"o_{d}", "game_date": d, "season": 2026, "player_id": "p_opp", "player_name": "Beta Big", "player_key": "beta big", "team": "DEN", "opponent": "PHX", "home": 1.0, "minutes": 32.0, "pts": 15.0, "reb": 10.0, "ast": 2.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0})
        rows.append({"game_id": f"f_{d}", "game_date": d, "season": 2026, "player_id": "p_fa", "player_name": "Waiver Spark", "player_key": "waiver spark", "team": "MIA", "opponent": "ORL", "home": 1.0, "minutes": 20.0, "pts": 10.0, "reb": 2.0, "ast": 2.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0})

    # Target Week 5 (2026-11-16..2026-11-22)
    rows.extend([
        {"game_id": "w5_s1", "game_date": "2026-11-17", "season": 2026, "player_id": "p_star", "player_name": "Alpha Star", "player_key": "alpha star", "team": "BOS", "opponent": "CLE", "home": 1.0, "minutes": 35.0, "pts": 32.0, "reb": 6.0, "ast": 4.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0},
        {"game_id": "w5_s2", "game_date": "2026-11-19", "season": 2026, "player_id": "p_star", "player_name": "Alpha Star", "player_key": "alpha star", "team": "BOS", "opponent": "MIL", "home": 0.0, "minutes": 36.0, "pts": 40.0, "reb": 8.0, "ast": 6.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0},
        {"game_id": "w5_b1", "game_date": "2026-11-18", "season": 2026, "player_id": "p_bust", "player_name": "Cold Guard", "player_key": "cold guard", "team": "NYK", "opponent": "PHI", "home": 1.0, "minutes": 24.0, "pts": 6.0, "reb": 0.0, "ast": 0.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0},
        {"game_id": "w5_bn1", "game_date": "2026-11-18", "season": 2026, "player_id": "p_bench", "player_name": "Bench Boom", "player_key": "bench boom", "team": "LAL", "opponent": "GSW", "home": 1.0, "minutes": 30.0, "pts": 26.0, "reb": 6.0, "ast": 4.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0},
        {"game_id": "w5_o1", "game_date": "2026-11-18", "season": 2026, "player_id": "p_opp", "player_name": "Beta Big", "player_key": "beta big", "team": "DEN", "opponent": "UTA", "home": 1.0, "minutes": 32.0, "pts": 20.0, "reb": 10.0, "ast": 0.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0},
        {"game_id": "w5_f1", "game_date": "2026-11-18", "season": 2026, "player_id": "p_fa", "player_name": "Waiver Spark", "player_key": "waiver spark", "team": "MIA", "opponent": "TOR", "home": 1.0, "minutes": 34.0, "pts": 30.0, "reb": 6.0, "ast": 8.0, "stl": 0.0, "blk": 0.0, "fg3m": 0.0, "tov": 0.0},
    ])
    hist_df = pd.DataFrame(rows)
    weekly_records = [
        {"season": "2026", "week": 4, "roster_id": 1, "manager": "TeamOne", "matchup_id": 1, "points": 30.0, "opp_points": 35.0, "h2h_win": 0.0, "starters": ["p_star", "p_bust"], "starters_points": [20.0, 10.0], "players": ["p_star", "p_bust", "p_bench"]},
        {"season": "2026", "week": 4, "roster_id": 2, "manager": "TeamTwo", "matchup_id": 1, "points": 35.0, "opp_points": 30.0, "h2h_win": 1.0, "starters": ["p_opp"], "starters_points": [35.0], "players": ["p_opp"]},
        {"season": "2026", "week": 5, "roster_id": 1, "manager": "TeamOne", "matchup_id": 1, "points": 48.0, "opp_points": 30.0, "h2h_win": 1.0, "starters": ["p_star", "p_bust"], "starters_points": [42.0, 6.0], "players": ["p_star", "p_bust", "p_bench"]},
        {"season": "2026", "week": 5, "roster_id": 2, "manager": "TeamTwo", "matchup_id": 1, "points": 30.0, "opp_points": 48.0, "h2h_win": 0.0, "starters": ["p_opp"], "starters_points": [30.0], "players": ["p_opp"]},
    ]

    recap = build_weekly_recap(
        snapshot=snap,
        history_df=hist_df,
        weekly_records=weekly_records,
        target_week=5,
        week_start="2026-11-16",
        week_end="2026-11-22",
    )
    assert recap["is_final"] is True
    assert recap["player_scoreboard"]["top_fpts"][0]["player_name"] == "Alpha Star"
    assert recap["player_scoreboard"]["top_fpts"][0]["peak_fpts"] == 54.0  # dynamic scoring: 40+8+6
    assert recap["player_scoreboard"]["top_locked"][0]["player_name"] == "Alpha Star"
    assert recap["player_scoreboard"]["top_locked"][0]["locked_fpts"] == 42.0
    assert recap["player_scoreboard"]["top_locked"][0]["is_confirmed_lock"] is True
    assert recap["player_scoreboard"]["most_improved"][0]["player_name"] == "Waiver Spark"  # 44 vs 14 (+30)
    assert recap["player_scoreboard"]["worst_starters"][0]["player_name"] == "Cold Guard"  # 6 vs 22 (-16)
    assert any(r["player_name"] == "Bench Boom" for r in recap["player_scoreboard"]["bench_and_fa"])
    assert any(r["player_name"] == "Waiver Spark" for r in recap["player_scoreboard"]["bench_and_fa"])

    t1_rec = next(t for t in recap["team_recap"] if t["roster_id"] == 1)
    # Starter oracle = 54 (Alpha) + 6 (Cold) = 60.0; Full-roster slot-constrained (PG, C) with Bench Boom (36 PG) cannot exceed 54+6 since C slot empty -> 60.0
    assert t1_rec["starter_oracle"] == 60.0
    assert t1_rec["pts_left"] == 12.0
    assert t1_rec["delta_vs_prev_week"] == 18.0
    assert recap["season_highs"]["top_games"][0]["fpts"] == 54.0
    assert recap["season_highs"]["top_locked"][0]["locked_fpts"] == 42.0
    assert recap["season_highs"]["top_teams"][0]["points"] == 48.0
    assert "Week 5 Recap" in recap["share_text"]
    assert len(recap["awards"]["player_spotlights"]) >= 5
    assert len(recap["awards"]["team_awards"]) >= 5

    # API test: GET /api/league/recap returns 200 and strictly valid JSON (no NaN/Inf)
    srv.clear_caches()
    monkeypatch.setattr(srv, "_load_snapshot_bundles", lambda cfg, wk: (snap, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "2026-11-16", "2026-11-22"))
    monkeypatch.setattr(srv, "_load_logs_cached", lambda cfg: hist_df)
    monkeypatch.setattr(srv, "_load_manager_history_cached", lambda cfg: weekly_records)
    client = TestClient(srv.create_app(firebase_config=srv.FirebaseRuntimeConfig(enabled=False)))
    r = client.get("/api/league/recap?league_id=L_RC&week=5")
    assert r.status_code == 200
    parsed = json.loads(r.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Bad JSON constant: {c}")))
    assert parsed["week"] == 5 and parsed["player_scoreboard"]["top_fpts"][0]["peak_fpts"] == 54.0

