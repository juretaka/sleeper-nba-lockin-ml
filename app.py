"""Interactive Streamlit Dashboard for Desktop & Mobile (Streamlit Community Cloud)."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sleeper_lockin.cli import get_week_date_bounds, load_combined_game_logs, run_fetch_data, run_train
from sleeper_lockin.config import load_config
from sleeper_lockin.data.espn import fetch_schedule_range
from sleeper_lockin.data.sleeper import SleeperClient
from sleeper_lockin.engine.backtest import run_walk_forward_backtest
from sleeper_lockin.engine.draft_analyzer import analyze_draft
from sleeper_lockin.engine.lockin_dp import analyze_matchup
from sleeper_lockin.engine.power_rankings import simulate_league_season
from sleeper_lockin.engine.trades import compute_ros_valuations, evaluate_trade
from sleeper_lockin.engine.waivers import rank_waiver_targets
from sleeper_lockin.model import LockInHybridModel

st.set_page_config(
    page_title="Sleeper NBA Lock-In Suite",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def _load_model(model_path_str: str):
    from pathlib import Path
    return LockInHybridModel.load(Path(model_path_str))


@st.cache_data(ttl=600, show_spinner=False)
def _load_snapshot_and_schedules(league_id: str, week_override: int | None):
    cfg = load_config(league_id=league_id)
    client = SleeperClient(cache_dir=cfg.cache_dir)
    snap = client.get_league_snapshot(league_id, week=week_override)
    wk_start, wk_end = get_week_date_bounds(snap.season_start_date, snap.week)
    nxt_start, nxt_end = get_week_date_bounds(snap.season_start_date, snap.week + 1)
    po_start, _ = get_week_date_bounds(snap.season_start_date, snap.playoff_week_start)
    _, po_end = get_week_date_bounds(snap.season_start_date, snap.playoff_week_start + 2)

    wk_sched = fetch_schedule_range(wk_start, wk_end, cache_path=cfg.cache_dir / f"sched_wk_{snap.week}.parquet", cache_ttl_hours=1.0)
    nxt_sched = fetch_schedule_range(nxt_start, nxt_end, cache_path=cfg.cache_dir / f"sched_wk_{snap.week+1}.parquet", cache_ttl_hours=6.0)
    fut_sched = fetch_schedule_range(wk_start, po_end, cache_path=cfg.cache_dir / f"sched_ros_{snap.season}.parquet", cache_ttl_hours=12.0)
    return snap, wk_sched, nxt_sched, fut_sched, po_start, po_end


@st.cache_data(ttl=3600, show_spinner=False)
def _load_draft_and_adp(league_id: str, season: str, scoring_items: tuple[tuple[str, float], ...]):
    cfg = load_config(league_id=league_id)
    client = SleeperClient(cache_dir=cfg.cache_dir)
    drafts = client.get_league_drafts(league_id)
    if not drafts:
        return [], {}
    picks = client.get_draft_picks(str(drafts[0]["draft_id"]))
    adp_map = client.get_season_adp_projections(season, scoring=dict(scoring_items))
    return picks, adp_map


def main() -> None:
    cfg = load_config()
    st.title("🏀 Sleeper NBA Lock-In ML & Guidance Suite")

    with st.sidebar:
        st.header("League Controls")
        league_id = st.text_input("Sleeper League ID", value=cfg.league_id)
        week_input = st.number_input("Week (0 = current)", min_value=0, max_value=26, value=0, step=1)
        week_override = None if week_input == 0 else int(week_input)

        if st.button("🔄 Refresh Live Sleeper & Boxscores", width="stretch"):
            with st.spinner("Syncing latest ESPN boxscores & clearing caches..."):
                run_fetch_data(cfg, include_prev_season=not cfg.game_logs_25_26_path.exists())
                st.cache_data.clear()
                st.rerun()

    try:
        snapshot, wk_sched, nxt_sched, fut_sched, po_start, po_end = _load_snapshot_and_schedules(
            league_id, week_override
        )
    except Exception as exc:
        st.error(f"Could not load Sleeper league `{league_id}`: {exc}")
        return

    team_names = [t.display_name for t in snapshot.teams.values()]
    default_idx = next((i for i, n in enumerate(team_names) if cfg.username.lower() in n.lower()), 0)

    with st.sidebar:
        selected_user = st.selectbox("Your Team", options=team_names, index=default_idx)
        my_team = snapshot.find_team_by_username(selected_user)
        opp_team = snapshot.find_opponent(my_team.roster_id)
        st.caption(
            f"**{snapshot.league_name}** • Week {snapshot.week} • "
            f"{my_team.wins}-{my_team.losses} vs {opp_team.display_name if opp_team else 'Bye'}"
        )

    if not cfg.model_path.exists():
        st.warning("Trained v5 model artifact not found yet. Run `python -m sleeper_lockin fetch-data` and `train`, or click below.")
        if st.button("Train v5 Model Now"):
            with st.spinner("Fetching data & training v5 model..."):
                run_fetch_data(cfg, include_prev_season=True)
                run_train(cfg)
                st.rerun()
        return

    model = _load_model(str(cfg.model_path))
    raw_df = load_combined_game_logs(cfg)

    # Interactive Lock/Open overrides for players who already scored this week
    with st.sidebar:
        st.divider()
        st.subheader("Lock Status Overrides")
        st.caption("Mark players you already locked in Sleeper:")
        locked_overrides: dict[str, bool] = {}
        for pid in my_team.players:
            pts = my_team.players_points.get(pid, 0.0)
            info = snapshot.players_db.get(pid)
            if info and pts > 0:
                if st.checkbox(f"{info.full_name} ({pts:.1f})", value=False, key=f"lock_{pid}"):
                    locked_overrides[pid] = True

    with st.spinner("Running v5 projections & 40,000-trial Lock-In DP..."):
        matchup = analyze_matchup(
            my_team=my_team,
            opp_team=opp_team,
            snapshot=snapshot,
            history_df=raw_df,
            week_schedule_df=wk_sched,
            model=model,
            locked_overrides=locked_overrides,
            n_sims=cfg.n_sims,
            seed=cfg.seed,
        )

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "🎯 Matchup & Lock-In",
            "🌊 Waivers & Streaming",
            "🔁 Trade & ROS",
            "🏆 Power Rankings",
            "📋 Draft & ADP Analyzer",
            "🧪 Model & Backtest",
        ]
    )

    with tab1:
        my_res = matchup["my"]
        opp_res = matchup["opp"]
        c1, c2, c3, c4 = st.columns(4)
        wp = matchup["win_prob"]
        c1.metric("Win Probability", f"{wp*100:.1f}%" if wp is not None else "N/A",
                  delta=f"{matchup['margin_mean']:+.1f} pts" if matchup["margin_mean"] is not None else None)
        c2.metric(f"{my_team.display_name} Proj", f"{my_res['mean']:.1f}", f"SD {my_res['sd']:.1f}")
        if opp_res:
            c3.metric(f"{opp_team.display_name} Proj", f"{opp_res['mean']:.1f}", f"SD {opp_res['sd']:.1f}")
            c4.metric("10th–90th Range", f"{my_res['p10']:.0f} – {my_res['p90']:.0f}")

        if opp_res:
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=my_res["total_draws"], name=my_team.display_name, opacity=0.65, nbinsx=60))
            fig.add_trace(go.Histogram(x=opp_res["total_draws"], name=opp_team.display_name, opacity=0.55, nbinsx=60))
            fig.update_layout(barmode="overlay", title="Simulated Weekly Score Distributions (40k Trials)", height=320, margin=dict(t=40, b=20))
            st.plotly_chart(fig, width="stretch")

        st.subheader("Lock vs. Pass Decision Matrix")
        if matchup["decisions"]:
            dec_df = pd.DataFrame(matchup["decisions"])
            dec_df["win_delta_pct"] = dec_df["win_prob_delta"].map(lambda x: f"{x*100:+.1f}%" if pd.notna(x) else "-")
            show_cols = ["slot", "player_name", "team", "status", "current_score", "next_game", "next_pred", "ev_cutoff", "win_opt_cutoff", "recommendation", "win_delta_pct"]
            st.dataframe(dec_df[show_cols], width="stretch", hide_index=True)
        else:
            st.info("No open Lock-In decisions remaining this week.")

        st.subheader("Optimal Legal Lineup Breakdown")
        roster_rows = []
        for pid in my_res["starter_ids"] + my_res["bench_ids"]:
            p = my_res["plans"][pid]
            roster_rows.append(
                {
                    "Slot": p.slot,
                    "Player": p.player_name,
                    "Team": p.team,
                    "Status": p.status,
                    "Sleeper Pts": round(p.sleeper_score, 1),
                    "Slot EV": round(p.ev_total, 1),
                    "Rem Games": len(p.remaining_games),
                }
            )
        st.dataframe(pd.DataFrame(roster_rows), width="stretch", hide_index=True)

    with tab2:
        st.subheader("Top Waiver & Streaming Targets (Ranked by Win% Gain)")
        with st.spinner("Evaluating top 150 free agents..."):
            opp_draws = opp_res["total_draws"] if opp_res else None
            w_df = rank_waiver_targets(
                snapshot=snapshot,
                history_df=raw_df,
                week_schedule_df=wk_sched,
                next_week_schedule_df=nxt_sched,
                model=model,
                my_analysis=my_res,
                opp_draws=opp_draws,
                n_sims=cfg.n_sims,
                seed=cfg.seed,
            )
        if len(w_df) > 0:
            disp = w_df.copy()
            if "win_pct_gain" in disp.columns:
                disp["win_pct_gain"] = disp["win_pct_gain"].map(lambda x: f"{x*100:+.2f}%" if pd.notna(x) else "-")
            st.dataframe(
                disp[["player_name", "team", "positions", "rem_games", "rem_week_ev", "next_week_ev", "win_pct_gain", "tags", "replaces", "schedule"]],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No waiver targets with remaining games found.")

    with tab3:
        st.subheader("Trade Machine & Rest-of-Season / Playoff Valuations")
        with st.spinner("Computing ROS & Playoff Weeks 22-24 valuations..."):
            ros_df = compute_ros_valuations(
                history_df=raw_df,
                future_schedule_df=fut_sched,
                playoff_start_date=po_start,
                playoff_end_date=po_end,
                snapshot=snapshot,
                model=model,
                seed=cfg.seed,
            )
        col_a, col_b = st.columns(2)
        other_names = [n for n in team_names if n != my_team.display_name]
        partner_name = col_b.selectbox("Trade Partner", options=other_names)
        partner_team = snapshot.find_team_by_username(partner_name)

        def _label_map(pids):
            return {
                f"{snapshot.players_db[p].full_name} ({snapshot.players_db[p].team})": p
                for p in pids
                if p in snapshot.players_db
            }

        a_map = _label_map(my_team.players)
        b_map = _label_map(partner_team.players)
        give_a_lbls = col_a.multiselect(f"{my_team.display_name} sends:", options=list(a_map.keys()))
        give_b_lbls = col_b.multiselect(f"{partner_team.display_name} sends:", options=list(b_map.keys()))

        if give_a_lbls or give_b_lbls:
            res_t = evaluate_trade(
                team_a=my_team,
                team_b=partner_team,
                give_a_ids=[a_map[x] for x in give_a_lbls],
                give_b_ids=[b_map[x] for x in give_b_lbls],
                ros_df=ros_df,
                snapshot=snapshot,
            )
            tc1, tc2, tc3 = st.columns(3)
            tc1.metric(f"{my_team.display_name} Weekly EV Δ", f"{res_t['a_delta_weekly_ev']:+.2f}", f"Playoff Δ {res_t['a_delta_playoff_ev']:+.2f}")
            tc2.metric(f"{partner_team.display_name} Weekly EV Δ", f"{res_t['b_delta_weekly_ev']:+.2f}", f"Playoff Δ {res_t['b_delta_playoff_ev']:+.2f}")
            tc3.metric("Waiver Replacement EV", f"{res_t['replacement_weekly_ev']:.1f}")

        st.dataframe(
            ros_df[["player_name", "team", "injury_status", "ros_pg_mu", "weekly_lockin_ev", "playoff_weekly_ev", "rem_reg_games", "playoff_games", "rostered"]].head(60),
            width="stretch",
            hide_index=True,
        )

    with tab4:
        st.subheader("League Power Rankings & Playoff Bracket Simulation (10k Seasons)")
        client = SleeperClient(cache_dir=cfg.cache_dir)
        with st.spinner("Simulating remaining regular season & 6-team playoffs..."):
            pr_df = simulate_league_season(snapshot, ros_df, client=client, n_sims=cfg.season_sims, seed=cfg.seed)
        st.dataframe(pr_df, width="stretch", hide_index=True)
        fig_pr = px.bar(
            pr_df,
            x="team",
            y=["playoff_pct", "bye_pct", "champ_pct"],
            barmode="group",
            title="Playoff, Top-2 Bye & Championship Probabilities (%)",
        )
        st.plotly_chart(fig_pr, width="stretch")

    with tab5:
        st.subheader("Draft & ADP Value Analyzer")
        with st.spinner("Loading Sleeper draft picks, ADP & season actuals..."):
            scoring_items = tuple(sorted((k, float(v)) for k, v in snapshot.scoring_settings.items()))
            draft_picks, adp_map = _load_draft_and_adp(league_id, snapshot.season, scoring_items)
        if not draft_picks:
            st.info("No completed draft found for this league.")
        else:
            da = analyze_draft(
                snapshot=snapshot,
                history_df=raw_df,
                draft_picks=draft_picks,
                adp_map=adp_map,
                scoring=snapshot.scoring_settings,
            )
            picks_df = da["picks_df"]
            grades_df = da["team_grades_df"]
            undrafted_df = da["undrafted_df"]
            round_df = da["round_summary_df"]

            my_grade = grades_df[grades_df["manager"] == my_team.display_name]
            if len(my_grade) > 0:
                mg = my_grade.iloc[0]
                dc1, dc2, dc3, dc4, dc5 = st.columns(5)
                dc1.metric("Your Draft Grade", str(mg["grade"]), f"Rank #{int(mg['draft_rank'])}")
                dc2.metric("Total Lock-In Surplus", f"{mg['total_surplus_fpts']:+.1f}", f"Avg {mg['avg_weekly_surplus']:+.2f}/wk")
                dc3.metric("Pick Hit Rate", f"{mg['hit_rate_pct']:.1f}%", f"{mg['still_rostered_pct']:.0f}% still rostered")
                dc4.metric("Best Steal", mg["best_steal"].split(" (")[0], mg["best_steal"].split(" (", 1)[1].rstrip(")"))
                dc5.metric("Biggest Miss", mg["biggest_bust"].split(" (")[0], mg["biggest_bust"].split(" (", 1)[1].rstrip(")"))

            ctrl_col1, ctrl_col2 = st.columns(2)
            x_axis_mode = ctrl_col1.radio("X-Axis Comparison", ["Draft Pick #", "Sleeper ADP"], horizontal=True)
            y_axis_mode = ctrl_col2.radio("Y-Axis Metric", ["Total Lock-In FPTS", "Weekly Lock-In Avg", "Per-Game Avg FPTS"], horizontal=True)

            x_col = "pick_no" if x_axis_mode == "Draft Pick #" else "adp_std"
            y_col = (
                "total_lockin_fpts"
                if y_axis_mode == "Total Lock-In FPTS"
                else ("weekly_lockin_avg" if y_axis_mode == "Weekly Lock-In Avg" else "avg_fpts")
            )
            plot_df = picks_df.dropna(subset=[x_col]).copy()
            fig_d = px.scatter(
                plot_df,
                x=x_col,
                y=y_col,
                color="surplus_total_fpts",
                color_continuous_scale="RdYlGn",
                color_continuous_midpoint=0.0,
                hover_data=["player_name", "team", "drafted_by", "pick_no", "adp_std", "actual_rank_lockin", "surplus_total_fpts", "verdict"],
                title=f"Draft Value Curve: {y_axis_mode} vs {x_axis_mode}",
                height=420,
            )
            if x_col == "pick_no" and y_col in {"total_lockin_fpts", "weekly_lockin_avg"}:
                exp_col = "expected_total_lockin" if y_col == "total_lockin_fpts" else "expected_weekly_lockin"
                curve_df = picks_df.sort_values("pick_no")
                fig_d.add_trace(
                    go.Scatter(
                        x=curve_df["pick_no"],
                        y=curve_df[exp_col],
                        mode="lines",
                        name="Expected Value Curve",
                        line=dict(color="#38bdf8", width=2.5, dash="dash"),
                    )
                )
            st.plotly_chart(fig_d, width="stretch")

            st.subheader("Manager Draft Report Cards")
            st.dataframe(grades_df, width="stretch", hide_index=True)

            st.subheader("Pick-by-Pick Draft & ADP Explorer")
            f1, f2, f3 = st.columns(3)
            mgr_filter = f1.multiselect("Filter Manager", options=sorted(picks_df["drafted_by"].unique()))
            verd_filter = f2.multiselect("Filter Verdict", options=["League-Winner", "Steal", "Fair Value", "Underperforming", "Bust / Injured"])
            max_r = int(picks_df["round"].max()) if len(picks_df) else 14
            rnd_range = f3.slider("Rounds", min_value=1, max_value=max(1, max_r), value=(1, max(1, max_r)))

            filt = picks_df[(picks_df["round"] >= rnd_range[0]) & (picks_df["round"] <= rnd_range[1])]
            if mgr_filter:
                filt = filt[filt["drafted_by"].isin(mgr_filter)]
            if verd_filter:
                filt = filt[filt["verdict"].isin(verd_filter)]
            show_d_cols = [
                "pick_no", "round", "drafted_by", "current_owner", "player_name", "team",
                "adp_std", "draft_vs_adp", "games_played", "avg_fpts", "preseason_proj_fpts",
                "weekly_lockin_avg", "total_lockin_fpts", "expected_total_lockin",
                "surplus_total_fpts", "actual_rank_lockin", "rank_vs_pick", "verdict",
            ]
            st.dataframe(filt[show_d_cols], width="stretch", hide_index=True)

            col_u, col_r = st.columns([1.4, 1.0])
            with col_u:
                st.subheader("Top Undrafted Gems / Waiver Breakouts")
                st.dataframe(undrafted_df.head(20), width="stretch", hide_index=True)
            with col_r:
                st.subheader("Round-by-Round Value")
                st.dataframe(round_df, width="stretch", hide_index=True)

    with tab6:
        st.subheader("v5 Model Audit & Walk-Forward Backtest")
        if st.button("Run / Refresh Walk-Forward Backtest"):
            with st.spinner("Running walk-forward backtest..."):
                run_walk_forward_backtest(raw_df, scoring=snapshot.scoring_settings, report_path=cfg.backtest_report_path)
        if cfg.backtest_report_path.exists():
            rep = json.loads(cfg.backtest_report_path.read_text(encoding="utf-8"))
            m = rep["metrics"]
            pol = rep["lockin_policy"]
            bc1, bc2, bc3, bc4 = st.columns(4)
            bc1.metric("v5 MAE vs Avg", f"{m['v5_mae']:.3f}", f"{m['v5_mae'] - m['season_avg_mae']:+.3f}")
            bc2.metric("68% Conformal Cov", f"{m['overall_68_coverage_pct']:.1f}%")
            bc3.metric("v5 DP FPTS/slot", f"{pol['v5_dp_fpts']:.2f}", f"+{pol['edge_vs_naive']:.2f} vs Naive")
            bc4.metric("Edge vs Passive", f"+{pol['edge_vs_passive']:.2f}")
            st.write("**Tier Calibration Breakdown**")
            st.dataframe(pd.DataFrame(rep["tier_calibration"]), width="stretch", hide_index=True)
            st.write("**Top Features (Standardized Ridge |Beta|)**")
            st.dataframe(pd.DataFrame(rep["feature_importance"]), width="stretch", hide_index=True)
        else:
            st.info("Click the button above or run `python -m sleeper_lockin backtest` to generate `artifacts/backtest_report.json`.")


if __name__ == "__main__":
    main()
