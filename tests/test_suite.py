"""Unit and integration tests for sleeper-nba-lockin-ml v5."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sleeper_lockin.data.sleeper import LeagueSnapshot, PlayerInfo, TeamState
from sleeper_lockin.engine.draft_analyzer import analyze_draft
from sleeper_lockin.engine.lockin_dp import (
    optimize_lineup,
    solve_ev_dp,
    solve_matchup_aware_cutoff,
)
from sleeper_lockin.engine.trades import evaluate_trade
from sleeper_lockin.features import V5_FEATURES, build_live_player_features, engineer_causal_features
from sleeper_lockin.utils import calc_fpts_vec, normalize_name, normalize_team


def test_normalize_name_and_team():
    assert normalize_name("Alperen Şengün") == "alperen sengun"
    assert normalize_name("Wendell Carter Jr.") == "wendell carter"
    assert normalize_name("P.J. Washington") == "pj washington"
    assert normalize_name("Jaren Jackson Jr.") == "jaren jackson"
    assert normalize_team("SA") == "SAS"
    assert normalize_team("NY") == "NYK"
    assert normalize_team("UTAH") == "UTA"
    assert normalize_team("GS") == "GSW"
    assert normalize_team("WSH") == "WAS"


def test_calc_fpts_vec_custom_and_bonuses():
    df = pd.DataFrame(
        [
            {"pts": 42, "reb": 12, "ast": 10, "stl": 1, "blk": 1, "fg3m": 4, "tov": 3},
            {"pts": 10, "reb": 10, "ast": 2, "stl": 0, "blk": 0, "fg3m": 0, "tov": 1},
        ]
    )
    # Row 0: 0.5*42 + 12 + 10 + 2 + 2 + 2 - 3 + dd(1) + td(2) + 40p(2) = 51.0
    # Row 1: 5 + 10 + 2 - 1 + dd(1) = 17.0
    res = calc_fpts_vec(df)
    assert np.allclose(res, [51.0, 17.0])

    # Custom scoring override (1 pt per pts instead of 0.5)
    res_custom = calc_fpts_vec(df, scoring={"pts": 1.0})
    assert np.allclose(res_custom, [72.0, 22.0])


def _make_synthetic_logs(n_games: int = 8) -> pd.DataFrame:
    dates = pd.date_range("2026-10-20", periods=n_games, freq="2D")
    rows = []
    for i, d in enumerate(dates):
        gid = f"g{i}"
        # Star player A on NYK, rim protector B on BOS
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
                "is_nba_cup": 0.0,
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
                "is_nba_cup": 0.0,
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
                "is_nba_cup": 0.0,
            }
        )
    return pd.DataFrame(rows)


def test_causal_features_no_future_leakage():
    df1 = _make_synthetic_logs(6)
    df2 = _make_synthetic_logs(8)
    # Perturb future games (games 6 & 7) massively
    df2.loc[df2["game_id"].isin(["g6", "g7"]), "pts"] = 99.0

    f1 = engineer_causal_features(df1)
    f2 = engineer_causal_features(df2)
    f2_early = f2[f2["game_id"].isin([f"g{i}" for i in range(6)])].reset_index(drop=True)

    for col in V5_FEATURES:
        assert np.allclose(f1[col].to_numpy(), f2_early[col].to_numpy()), f"Leakage detected in {col}"


def test_live_feature_parity_and_injury_vacuum():
    hist = _make_synthetic_logs(6)
    # Next game NYK @ UTA on a B2B (day after g5) with Brunson & Porzingis Out
    g5_date = hist["game_date"].max()
    next_date = g5_date + pd.Timedelta(days=1)
    upcoming = pd.DataFrame(
        [
            {
                "game_id": "g_next",
                "game_date": next_date,
                "team": "NYK",
                "opponent": "UTA",
                "home": 0.0,
                "is_nba_cup": 1.0,
                "completed": False,
            }
        ]
    )
    live = build_live_player_features(
        history_df=hist,
        upcoming_games_df=upcoming,
        player_team_map={"karl anthony towns": "NYK"},
        injured_out_keys_by_team={
            "NYK": {"jalen brunson"},
            "UTA": set(),
        },
    )
    assert len(live) == 1
    row = live.iloc[0]
    assert row["team_is_b2b"] == 1.0
    assert row["is_altitude_b2b"] == 1.0
    assert row["teammate_fpts_vacuum"] > 0.5
    assert row["is_nba_cup"] == 1.0
    assert row["cup_x_star"] > 0.0
    for col in V5_FEATURES:
        assert np.isfinite(row[col])


def test_lockin_dp_and_matchup_cutoff_monotonicity():
    rng = np.random.default_rng(7)
    rem_draws, V = solve_ev_dp([(25.0, 7.0), (25.0, 7.0)], [1.0, 1.0], n_sims=10_000, rng=rng)
    assert V[0] > 25.0  # Optimal stopping over 2 games beats single-game EV
    assert V[1] >= 23.0

    other = rng.normal(180.0, 20.0, size=10_000)
    opp_ahead = rng.normal(170.0, 20.0, size=10_000)  # We are comfortably ahead
    opp_behind = rng.normal(240.0, 20.0, size=10_000)  # We are far behind

    res_ahead = solve_matchup_aware_cutoff(22.0, rem_draws, other, opp_ahead)
    res_behind = solve_matchup_aware_cutoff(22.0, rem_draws, other, opp_behind)
    # When ahead, Win%-optimal cutoff should be lower (protect floor) than when behind (chase ceiling)
    assert res_ahead["win_opt_cutoff"] < res_behind["win_opt_cutoff"]
    # Monotonicity: locking higher score cannot lower Win%
    r_low = solve_matchup_aware_cutoff(15.0, rem_draws, other, opp_ahead)
    r_high = solve_matchup_aware_cutoff(35.0, rem_draws, other, opp_ahead)
    assert r_high["p_win_lock"] >= r_low["p_win_lock"]


def test_bipartite_lineup_and_trade_replacement():
    evs = {"p1": 40.0, "p2": 35.0, "p3": 20.0}
    pos = {"p1": ("C",), "p2": ("PG",), "p3": ("C",)}
    slots = ["PG", "C", "UTIL", "BN"]
    assign, bench = optimize_lineup(evs, slots, pos)
    assert len(assign) == 3
    assert bench == []
    assert dict(assign)["PG"] == "p2"

    # Trade 2-for-1: Team A gives 2 players (25 + 22) for 1 star (38), gaining a waiver slot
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
            {"player_id": "a1", "weekly_lockin_ev": 25.0, "playoff_weekly_ev": 25.0, "rostered": True},
            {"player_id": "a2", "weekly_lockin_ev": 22.0, "playoff_weekly_ev": 22.0, "rostered": True},
            {"player_id": "b1", "weekly_lockin_ev": 38.0, "playoff_weekly_ev": 38.0, "rostered": True},
            {"player_id": "fa1", "weekly_lockin_ev": 18.0, "playoff_weekly_ev": 18.0, "rostered": False},
        ]
    )
    tr = evaluate_trade(team_a, team_b, ["a1", "a2"], ["b1"], ros_df, snap)
    # Team A before: 25+22=47. After: 38 + replacement(18) = 56 -> +9
    assert np.isclose(tr["a_delta_weekly_ev"], 9.0)


def test_draft_analyzer_curve_surplus_and_undrafted():
    players_db = {
        "p1": PlayerInfo("p1", "TopBust", "topbust", "NYK", ("C",), None, "ACT"),
        "p2": PlayerInfo("p2", "MidFair", "midfair", "BOS", ("PG",), None, "ACT"),
        "p3": PlayerInfo("p3", "LateSteal", "latesteal", "SAS", ("SF",), None, "ACT"),
        "p4": PlayerInfo("p4", "WaiverGem", "waivergem", "MIA", ("SG",), None, "ACT"),
    }
    team_a = TeamState(1, "u1", "Alpha", 5, 2, 0, 1000, 900, ["p1", "p3"], [], [], {}, 1, 0)
    team_b = TeamState(2, "u2", "Beta", 4, 3, 0, 950, 920, ["p2"], [], [], {}, 1, 0)
    snap = LeagueSnapshot(
        "L1", "Test", "2026", 4, "2026-10-20", 22, 6, 2,
        ["PG", "SF", "C"], {}, {1: team_a, 2: team_b}, players_db, {"p1", "p2", "p3"}, ["p4"], {}
    )
    picks = [
        {"pick_no": 1, "round": 1, "roster_id": 1, "player_id": "p1"},
        {"pick_no": 2, "round": 1, "roster_id": 2, "player_id": "p2"},
        {"pick_no": 3, "round": 2, "roster_id": 1, "player_id": "p3"},
    ]
    adp_map = {
        "p1": {"adp_std": 2.0, "preseason_proj_fpts": 35.0},
        "p2": {"adp_std": 1.0, "preseason_proj_fpts": 25.0},
        "p3": {"adp_std": 10.0, "preseason_proj_fpts": 15.0},
        "p4": {"adp_std": 80.0, "preseason_proj_fpts": 10.0},
    }
    # 3 weeks of games: p1 busts (10 pts/wk), p2 steady (25 pts/wk), p3 explodes (40 pts/wk), p4 undrafted gem (32 pts/wk)
    dates = pd.to_datetime(["2026-10-21", "2026-10-28", "2026-11-04"])
    rows = []
    for d in dates:
        for pid, pk, pname, tm, pts in [
            ("p1", "topbust", "TopBust", "NYK", 20.0),
            ("p2", "midfair", "MidFair", "BOS", 50.0),
            ("p3", "latesteal", "LateSteal", "SAS", 80.0),
            ("p4", "waivergem", "WaiverGem", "MIA", 64.0),
        ]:
            rows.append(
                {
                    "game_id": f"g_{d.strftime('%Y%m%d')}_{tm}",
                    "game_date": d,
                    "season": 2026,
                    "player_id": pid,
                    "player_name": pname,
                    "player_key": pk,
                    "team": tm,
                    "opponent": "ORL",
                    "home": 1.0,
                    "minutes": 30.0,
                    "pts": pts,
                    "reb": 0.0,
                    "ast": 0.0,
                    "stl": 0.0,
                    "blk": 0.0,
                    "fg3m": 0.0,
                    "tov": 0.0,
                }
            )
    hist_df = pd.DataFrame(rows)
    res = analyze_draft(snap, hist_df, picks, adp_map)
    pdf = res["picks_df"]
    assert len(pdf) == 3
    # Isotonic expected curve must be monotonically non-increasing in pick_no
    exp_vals = pdf.sort_values("pick_no")["expected_total_lockin"].to_numpy()
    assert np.all(np.diff(exp_vals) <= 1e-9)
    # LateSteal (#3, adp 10) should have positive surplus and positive draft_vs_adp
    p3_row = pdf[pdf["player_id"] == "p3"].iloc[0]
    assert p3_row["surplus_total_fpts"] > 0.0
    assert p3_row["draft_vs_adp"] == 7.0
    # TopBust (#1) should have negative surplus
    p1_row = pdf[pdf["player_id"] == "p1"].iloc[0]
    assert p1_row["surplus_total_fpts"] < 0.0
    # Undrafted WaiverGem must show up in undrafted_df
    assert "WaiverGem" in set(res["undrafted_df"]["player_name"])
    assert len(res["team_grades_df"]) == 2
