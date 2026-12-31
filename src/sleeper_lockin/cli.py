"""Unified CLI and end-to-end daily/training pipelines."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from typing import Mapping

import pandas as pd

from sleeper_lockin.brief import generate_daily_outputs
from sleeper_lockin.config import SuiteConfig, load_config
from sleeper_lockin.data.espn import fetch_schedule_range, sync_season_game_logs
from sleeper_lockin.data.sleeper import LeagueSnapshot, SleeperClient, load_player_bio_map
from sleeper_lockin.engine.backtest import run_walk_forward_backtest
from sleeper_lockin.engine.draft_analyzer import analyze_draft
from sleeper_lockin.engine.lockin_dp import (
    analyze_league_week,
    analyze_matchup,
    compute_weekly_win_trajectory,
)
from sleeper_lockin.engine.manager_history import analyze_manager_history
from sleeper_lockin.engine.power_rankings import simulate_league_season
from sleeper_lockin.engine.team_guide import build_weekly_team_guide, render_weekly_gameplan_md
from sleeper_lockin.engine.trades import compute_ros_valuations
from sleeper_lockin.engine.waivers import rank_waiver_targets
from sleeper_lockin.model import LockInHybridModel
from sleeper_lockin.snapshot_store import DailySnapshotStore, capture_trajectory_snapshots


def get_week_date_bounds(season_start_date: str, week: int) -> tuple[str, str]:
    """Return (monday_yyyy_mm_dd, sunday_yyyy_mm_dd) for Sleeper NBA fantasy week."""
    start_dt = datetime.strptime(season_start_date, "%Y-%m-%d").date()
    week1_mon = start_dt - timedelta(days=start_dt.weekday())
    mon = week1_mon + timedelta(days=7 * (week - 1))
    sun = mon + timedelta(days=6)
    return mon.strftime("%Y-%m-%d"), sun.strftime("%Y-%m-%d")


def load_combined_game_logs(cfg: SuiteConfig) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for p in (cfg.game_logs_25_26_path, cfg.game_logs_26_27_path):
        if p.exists():
            try:
                df = pd.read_parquet(p, use_threads=False)
            except TypeError:
                df = pd.read_parquet(p)
            df["game_date"] = pd.to_datetime(df["game_date"])
            frames.append(df)
    if not frames:
        raise FileNotFoundError(
            "No game log parquet files found. Run `python -m sleeper_lockin fetch-data` first."
        )
    return pd.concat(frames, ignore_index=True)


def run_fetch_data(
    cfg: SuiteConfig,
    include_prev_season: bool = True,
    force_refresh: bool = False,
) -> dict[str, int]:
    """Sync 2025-26 and 2026-27 ESPN boxscores into local Parquet files."""
    counts: dict[str, int] = {}
    if include_prev_season:
        df25 = sync_season_game_logs(
            season_label=2025,
            start_date="2025-10-21",
            end_date="2026-04-12",
            parquet_path=cfg.game_logs_25_26_path,
            cache_dir=cfg.cache_dir,
            force_refresh=force_refresh,
        )
        counts["2025-26"] = len(df25)

    today_str = date.today().strftime("%Y-%m-%d")
    start_26 = "2026-10-20"
    if today_str >= start_26:
        df26 = sync_season_game_logs(
            season_label=2026,
            start_date=start_26,
            end_date=today_str,
            parquet_path=cfg.game_logs_26_27_path,
            cache_dir=cfg.cache_dir,
            force_refresh=force_refresh,
        )
        counts["2026-27"] = len(df26)
    return counts


def run_train(cfg: SuiteConfig, scoring: Mapping[str, float] | None = None) -> LockInHybridModel:
    """Train v6.2 production model on all synced game logs and save artifacts."""
    raw_df = load_combined_game_logs(cfg)
    bio_map = load_player_bio_map(cfg.cache_dir)
    model = LockInHybridModel(seed=cfg.seed).fit_production(
        raw_df, scoring=scoring, player_bio_map=bio_map
    )
    model.save(cfg.model_path, cfg.model_meta_path)
    return model


def run_backtest(cfg: SuiteConfig, scoring: Mapping[str, float] | None = None) -> dict:
    """Run walk-forward backtest and save JSON report."""
    raw_df = load_combined_game_logs(cfg)
    bio_map = load_player_bio_map(cfg.cache_dir)
    return run_walk_forward_backtest(
        raw_df=raw_df,
        scoring=scoring,
        report_path=cfg.backtest_report_path,
        seed=cfg.seed,
        player_bio_map=bio_map,
    )


def run_daily_pipeline(
    cfg: SuiteConfig,
    week: int | None = None,
    locked_overrides: Mapping[str, bool] | None = None,
    sync_recent_boxscores: bool = True,
) -> dict:
    """Execute live sync, Lock-In matchup analysis, waivers, ROS/playoffs, and brief outputs."""
    if sync_recent_boxscores:
        run_fetch_data(cfg, include_prev_season=not cfg.game_logs_25_26_path.exists())

    if not cfg.model_path.exists():
        model = run_train(cfg)
    else:
        model = LockInHybridModel.load(cfg.model_path)

    client = SleeperClient(cache_dir=cfg.cache_dir)
    snapshot: LeagueSnapshot = client.get_league_snapshot(cfg.league_id, week=week)
    my_team = snapshot.find_team_by_username(cfg.username)
    opp_team = snapshot.find_opponent(my_team.roster_id)

    raw_df = load_combined_game_logs(cfg)
    wk_start, wk_end = get_week_date_bounds(snapshot.season_start_date, snapshot.week)
    next_start, next_end = get_week_date_bounds(snapshot.season_start_date, snapshot.week + 1)
    po_start, _ = get_week_date_bounds(snapshot.season_start_date, snapshot.playoff_week_start)
    _, po_end = get_week_date_bounds(snapshot.season_start_date, snapshot.playoff_week_start + 2)

    week_sched = fetch_schedule_range(
        wk_start, wk_end, cache_path=cfg.cache_dir / f"sched_wk_{snapshot.week}.parquet", cache_ttl_hours=1.0
    )
    next_sched = fetch_schedule_range(
        next_start, next_end, cache_path=cfg.cache_dir / f"sched_wk_{snapshot.week + 1}.parquet", cache_ttl_hours=6.0
    )
    future_sched = fetch_schedule_range(
        wk_start, po_end, cache_path=cfg.cache_dir / f"sched_ros_{snapshot.season}.parquet", cache_ttl_hours=12.0
    )

    snap_store = DailySnapshotStore(cfg.daily_snapshots_path)
    saved_snaps = (
        snap_store.get_matchup_snapshots(
            snapshot.league_id, snapshot.season, snapshot.week, my_team.roster_id, opp_team.roster_id
        )
        if opp_team is not None
        else None
    )

    matchup = analyze_matchup(
        my_team=my_team,
        opp_team=opp_team,
        snapshot=snapshot,
        history_df=raw_df,
        week_schedule_df=week_sched,
        model=model,
        locked_overrides=locked_overrides,
        n_sims=cfg.n_sims,
        seed=cfg.seed,
        saved_snapshots=saved_snaps,
    )
    if opp_team is not None and not locked_overrides:
        capture_trajectory_snapshots(
            snap_store,
            snapshot.league_id,
            snapshot.season,
            snapshot.week,
            my_team.roster_id,
            opp_team.roster_id,
            matchup.get("win_trajectory"),
            week_sched,
        )

    ros_df = compute_ros_valuations(
        history_df=raw_df,
        future_schedule_df=future_sched,
        playoff_start_date=po_start,
        playoff_end_date=po_end,
        snapshot=snapshot,
        model=model,
        seed=cfg.seed,
    )

    opp_draws = matchup["opp"]["total_draws"] if matchup["opp"] else None
    waiver_df = rank_waiver_targets(
        snapshot=snapshot,
        history_df=raw_df,
        week_schedule_df=week_sched,
        next_week_schedule_df=next_sched,
        model=model,
        my_analysis=matchup["my"],
        opp_draws=opp_draws,
        n_sims=cfg.n_sims,
        seed=cfg.seed,
        ros_df=ros_df,
    )

    rankings_df = simulate_league_season(
        snapshot=snapshot,
        ros_df=ros_df,
        client=client,
        n_sims=cfg.season_sims,
        seed=cfg.seed,
    )

    draft_analysis = None
    try:
        drafts = client.get_league_drafts(cfg.league_id)
        if drafts:
            picks = client.get_draft_picks(str(drafts[0]["draft_id"]))
            adp_map = client.get_season_adp_projections(
                snapshot.season, scoring=snapshot.scoring_settings
            )
            draft_analysis = analyze_draft(
                snapshot=snapshot,
                history_df=raw_df,
                draft_picks=picks,
                adp_map=adp_map,
                scoring=snapshot.scoring_settings,
            )
    except Exception:
        draft_analysis = None

    outputs = generate_daily_outputs(
        snapshot=snapshot,
        matchup=matchup,
        waiver_df=waiver_df,
        rankings_df=rankings_df,
        reports_dir=cfg.reports_dir,
        docs_dir=cfg.docs_dir,
        draft_analysis=draft_analysis,
    )

    guide = build_weekly_team_guide(
        snapshot=snapshot,
        matchup=matchup,
        ros_df=ros_df,
        rankings_df=rankings_df,
        week_schedule_df=week_sched,
    )
    guide_path = cfg.reports_dir / "weekly_gameplan.md"
    guide_path.write_text(render_weekly_gameplan_md(guide), encoding="utf-8")
    outputs["weekly_gameplan"] = guide_path

    return {
        "snapshot": snapshot,
        "matchup": matchup,
        "waiver_df": waiver_df,
        "ros_df": ros_df,
        "rankings_df": rankings_df,
        "draft_analysis": draft_analysis,
        "guide": guide,
        "outputs": outputs,
    }


def run_snapshot_day(
    cfg: SuiteConfig,
    week: int | None = None,
    sync_recent_boxscores: bool = True,
) -> dict:
    """Capture immutable Win% trajectory snapshots for every matchup in the league week."""
    if sync_recent_boxscores:
        run_fetch_data(cfg, include_prev_season=not cfg.game_logs_25_26_path.exists())

    if not cfg.model_path.exists():
        model = run_train(cfg)
    else:
        model = LockInHybridModel.load(cfg.model_path)

    client = SleeperClient(cache_dir=cfg.cache_dir)
    snapshot: LeagueSnapshot = client.get_league_snapshot(cfg.league_id, week=week)
    raw_df = load_combined_game_logs(cfg)
    wk_start, wk_end = get_week_date_bounds(snapshot.season_start_date, snapshot.week)
    week_sched = fetch_schedule_range(
        wk_start,
        wk_end,
        cache_path=cfg.cache_dir / f"sched_wk_{snapshot.week}.parquet",
        cache_ttl_hours=1.0,
    )

    lw = analyze_league_week(
        snapshot=snapshot,
        history_df=raw_df,
        week_schedule_df=week_sched,
        model=model,
        n_sims=min(10_000, max(4_000, cfg.n_sims)),
        seed=cfg.seed,
        slot_sims=500,
    )
    snap_store = DailySnapshotStore(cfg.daily_snapshots_path)
    total_recorded = 0
    for mu in lw["matchups"]:
        ra, rb = int(mu["team_a_id"]), int(mu["team_b_id"])
        existing_snaps = snap_store.get_matchup_snapshots(
            snapshot.league_id, snapshot.season, snapshot.week, ra, rb
        )
        traj = compute_weekly_win_trajectory(
            my_res=lw["teams"][ra],
            opp_res=lw["teams"][rb],
            history_df=raw_df,
            week_schedule_df=week_sched,
            scoring=snapshot.scoring_settings,
            team_a_name=snapshot.teams[ra].display_name,
            team_b_name=snapshot.teams[rb].display_name,
            saved_snapshots=existing_snaps,
        )
        total_recorded += capture_trajectory_snapshots(
            snap_store,
            snapshot.league_id,
            snapshot.season,
            snapshot.week,
            ra,
            rb,
            traj,
            week_sched,
        )

    return {
        "league_id": snapshot.league_id,
        "week": snapshot.week,
        "matchups": len(lw["matchups"]),
        "snapshots_recorded": total_recorded,
        "path": str(cfg.daily_snapshots_path),
    }


def run_draft_report(cfg: SuiteConfig) -> dict:
    """Analyze league draft & ADP performance and save reports/draft_report.json."""
    client = SleeperClient(cache_dir=cfg.cache_dir)
    snapshot = client.get_league_snapshot(cfg.league_id)
    drafts = client.get_league_drafts(cfg.league_id)
    if not drafts:
        raise RuntimeError(f"No drafts found for Sleeper league {cfg.league_id}")
    picks = client.get_draft_picks(str(drafts[0]["draft_id"]))
    adp_map = client.get_season_adp_projections(
        snapshot.season, scoring=snapshot.scoring_settings
    )
    raw_df = load_combined_game_logs(cfg)
    analysis = analyze_draft(
        snapshot=snapshot,
        history_df=raw_df,
        draft_picks=picks,
        adp_map=adp_map,
        scoring=snapshot.scoring_settings,
    )
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.reports_dir / "draft_report.json"
    out_payload = {
        "league_id": snapshot.league_id,
        "league_name": snapshot.league_name,
        "season": snapshot.season,
        "summary": analysis["summary"],
        "team_grades": analysis["team_grades_df"].to_dict(orient="records"),
        "round_summary": analysis["round_summary_df"].to_dict(orient="records"),
        "undrafted_top": analysis["undrafted_df"].head(20).to_dict(orient="records"),
    }
    out_path.write_text(json.dumps(out_payload, indent=2, default=str), encoding="utf-8")
    return analysis


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sleeper-lockin", description="Sleeper NBA Lock-In ML Suite")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch-data", help="Sync 2025-26 and 2026-27 NBA boxscores from ESPN")
    p_fetch.add_argument("--current-only", action="store_true", help="Only sync 2026-27 season")
    p_fetch.add_argument("--force-refresh", action="store_true", help="Re-fetch all boxscores (e.g. for Vegas/starter columns)")

    sub.add_parser("train", help="Train v5 model and save artifacts")
    sub.add_parser("backtest", help="Run walk-forward backtest and save report")

    p_daily = sub.add_parser("run-daily", help="Run live matchup, waiver, rankings & brief outputs")
    p_daily.add_argument("--league", default=None, help="Sleeper league ID")
    p_daily.add_argument("--user", default=None, help="Sleeper display name")
    p_daily.add_argument("--week", type=int, default=None, help="Fantasy week override")
    p_daily.add_argument("--no-sync", action="store_true", help="Skip ESPN boxscore refresh")

    p_snap = sub.add_parser("snapshot-day", help="Capture immutable daily Win% trajectory snapshots for all league matchups")
    p_snap.add_argument("--league", default=None, help="Sleeper league ID")
    p_snap.add_argument("--user", default=None, help="Sleeper display name")
    p_snap.add_argument("--week", type=int, default=None, help="Fantasy week override")
    p_snap.add_argument("--no-sync", action="store_true", help="Skip ESPN boxscore refresh")

    p_draft = sub.add_parser("draft-report", help="Analyze league draft picks vs ADP & actuals")
    p_draft.add_argument("--league", default=None, help="Sleeper league ID")
    p_draft.add_argument("--user", default=None, help="Sleeper display name")

    p_guide = sub.add_parser("weekly-guide", help="Generate weekly team analysis & per-game expectation guide")
    p_guide.add_argument("--league", default=None, help="Sleeper league ID")
    p_guide.add_argument("--user", default=None, help="Sleeper display name")
    p_guide.add_argument("--week", type=int, default=None, help="Fantasy week override")

    p_hist = sub.add_parser("manager-history", help="Holistic historical manager rankings & round-robin all-play analysis")
    p_hist.add_argument("--league", default=None, help="Sleeper league ID")
    p_hist.add_argument("--season", default="current", help="'current', 'all', or season year e.g. '2025'")
    p_hist.add_argument("--include-playoffs", action="store_true", help="Include playoff weeks")

    import os

    p_serve = sub.add_parser("serve", help="Launch the modern Pro Web Dashboard (FastAPI + HTML/JS)")
    p_serve.add_argument(
        "--host",
        default="0.0.0.0" if os.getenv("K_SERVICE") else "127.0.0.1",
        help="Bind host (default 127.0.0.1 locally, 0.0.0.0 on Cloud Run)",
    )
    p_serve.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "8050")),
        help="Bind port (default PORT env or 8050)",
    )
    p_serve.add_argument("--no-open", action="store_true", help="Do not automatically open the browser")

    p_pages = sub.add_parser("export-pages", help="Export full 9-tab static GitHub Pages dashboard into docs/")
    p_pages.add_argument("--league", default=None, help="Sleeper league ID")
    p_pages.add_argument("--user", default=None, help="Sleeper display name")
    p_pages.add_argument("--week", type=int, default=None, help="Fantasy week override")

    p_all = sub.add_parser("all", help="Fetch data, train, backtest, and run daily pipeline")
    p_all.add_argument("--league", default=None, help="Sleeper league ID")
    p_all.add_argument("--user", default=None, help="Sleeper display name")

    args = parser.parse_args(argv)
    cfg = load_config(
        league_id=getattr(args, "league", None),
        username=getattr(args, "user", None),
    )

    if args.command == "fetch-data":
        counts = run_fetch_data(
            cfg,
            include_prev_season=not args.current_only,
            force_refresh=args.force_refresh,
        )
        print(f"Synced game logs: {counts}")
    elif args.command == "train":
        m = run_train(cfg)
        print(f"Trained v6 model -> {cfg.model_path} | rows={m.metadata_.get('n_training_rows')} | tier_scales={m.tier_scales_}")
    elif args.command == "backtest":
        rep = run_backtest(cfg)
        print(f"Backtest ({rep['eval_season']}, n={rep['n_eval_games']:,}): {rep['metrics']}")
        print(f"Lock-In Policy: {rep['lockin_policy']}")
    elif args.command == "run-daily":
        res = run_daily_pipeline(cfg, week=args.week, sync_recent_boxscores=not args.no_sync)
        wp = res["matchup"]["win_prob"]
        print(f"Week {res['snapshot'].week} | Win%={wp*100:.1f}% | Brief -> {res['outputs']['md']}")
    elif args.command == "snapshot-day":
        res = run_snapshot_day(cfg, week=args.week, sync_recent_boxscores=not args.no_sync)
        print(
            f"Snapshots Week {res['week']} | Matchups={res['matchups']} | "
            f"Recorded={res['snapshots_recorded']} -> {res['path']}"
        )
    elif args.command == "draft-report":
        da = run_draft_report(cfg)
        print(f"Draft analyzed ({da['summary'].get('total_picks', 0)} picks) -> {cfg.reports_dir / 'draft_report.json'}")
        print(da["team_grades_df"][["draft_rank", "manager", "grade", "healthy_grade", "combined_surplus_fpts", "avg_availability_pct", "total_injury_drag_fpts", "best_steal", "biggest_bust"]].to_string(index=False))
    elif args.command == "weekly-guide":
        res = run_daily_pipeline(cfg, week=args.week, sync_recent_boxscores=False)
        print(f"Weekly Guide -> {res['outputs']['weekly_gameplan']}")
    elif args.command == "manager-history":
        client = SleeperClient(cache_dir=cfg.cache_dir)
        snapshot = client.get_league_snapshot(cfg.league_id)
        raw_hist = client.get_league_weekly_history(cfg.league_id)
        try:
            box_df = load_combined_game_logs(cfg)
        except FileNotFoundError:
            box_df = None
        mh = analyze_manager_history(
            raw_hist,
            season_filter=args.season,
            include_playoffs=args.include_playoffs,
            history_df=box_df,
            players_db=snapshot.players_db,
            scoring=snapshot.scoring_settings,
            roster_positions=snapshot.roster_positions,
        )
        cfg.reports_dir.mkdir(parents=True, exist_ok=True)
        out_p = cfg.reports_dir / "manager_history.json"
        out_p.write_text(
            json.dumps(
                {
                    "meta": mh["meta"],
                    "seasons_available": mh["seasons_available"],
                    "summary": mh["summary_df"].to_dict(orient="records"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Manager History ({args.season}, {mh['meta'].get('n_weeks', 0)} wks, lockin_eval_wks={mh['meta'].get('n_lockin_eval_weeks', 0)}) -> {out_p}")
        cols_pr = [
            "allplay_rank", "manager", "h2h_record", "allplay_win_pct", "schedule_luck_wins",
            "avg_fpts", "std_fpts", "norm_weekly_fpts", "avg_oracle_max", "oracle_capture_pct",
            "skill_vs_passive_wk", "lockin_skill_pct", "perfect_lock_pct", "lockin_grade",
        ]
        print(mh["summary_df"][cols_pr].to_string(index=False))
    elif args.command == "serve":
        import threading
        import webbrowser
        import uvicorn

        url = f"http://{args.host}:{args.port}"
        print(f"Launching Sleeper NBA Lock-In Pro Dashboard at {url}")
        if not args.no_open and not os.getenv("K_SERVICE"):
            threading.Timer(1.2, lambda: webbrowser.open(url)).start()
        uvicorn.run("sleeper_lockin.web.server:app", host=args.host, port=args.port)
    elif args.command == "export-pages":
        from sleeper_lockin.web.static_export import export_static_dashboard

        res = export_static_dashboard(cfg, week=args.week)
        m = res["manifest"]
        print(
            f"Exported static 9-tab dashboard (Wk {m.get('week')} | {len(res['files'])} JSON files | "
            f"{res['total_bytes'] / 1024:.1f} KB) -> {res['docs_dir']}"
        )
    elif args.command == "all":
        counts = run_fetch_data(cfg, include_prev_season=True)
        print(f"Synced: {counts}")
        m = run_train(cfg)
        print(f"Trained: {m.metadata_.get('n_training_rows')} rows")
        rep = run_backtest(cfg)
        print(f"Backtest: {rep['metrics']} | {rep['lockin_policy']}")
        res = run_daily_pipeline(cfg, sync_recent_boxscores=False)
        wp = res["matchup"]["win_prob"]
        print(f"Daily complete: Win%={wp*100:.1f}% -> {res['outputs']['html']}")
    return 0
