"""Sleeper NBA Lock-In ML & Guidance Suite — Polished Desktop & Mobile Dashboard."""

from __future__ import annotations

import html
import json
from pathlib import Path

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
from sleeper_lockin.engine.manager_history import analyze_manager_history
from sleeper_lockin.engine.power_rankings import simulate_league_season
from sleeper_lockin.engine.team_guide import build_weekly_team_guide, render_weekly_gameplan_md
from sleeper_lockin.engine.trades import compute_ros_valuations, default_ros_health_prob, evaluate_trade
from sleeper_lockin.engine.waivers import rank_waiver_targets
from sleeper_lockin.model import LockInHybridModel
from sleeper_lockin.ui_helpers import apply_table_gradients, render_table_legend

st.set_page_config(
    page_title="Sleeper NBA Lock-In Suite",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
  .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 100%; padding-left: 1.5rem; padding-right: 1.5rem; }
  .hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 18px 22px;
    margin-bottom: 16px;
  }
  .hero-title { font-size: 1.55rem; font-weight: 800; color: #F8FAFC; margin: 0; }
  .hero-sub { font-size: 0.92rem; color: #94A3B8; margin-top: 4px; }
  .kpi-card {
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 14px;
    padding: 14px 16px;
    height: 100%;
  }
  .kpi-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: #94A3B8; font-weight: 600; }
  .kpi-val { font-size: 1.75rem; font-weight: 800; color: #F8FAFC; margin: 4px 0 2px; }
  .kpi-sub { font-size: 0.85rem; color: #CBD5E1; }
  .call-card {
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 12px;
    padding: 13px 15px;
    margin-bottom: 10px;
  }
  .call-lock { border-left: 4px solid #22C55E; }
  .call-pass { border-left: 4px solid #F59E0B; }
  .call-stream { border-left: 4px solid #38BDF8; }
  .call-inj { border-left: 4px solid #A855F7; }
  .pill {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.03em;
  }
  .pill-lock { background: rgba(34,197,94,0.18); color: #4ADE80; }
  .pill-pass { background: rgba(245,158,11,0.18); color: #FBBF24; }
  .pill-stream { background: rgba(56,189,248,0.18); color: #38BDF8; }
  .pill-inj { background: rgba(168,85,247,0.18); color: #C084FC; }
  .call-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .call-why { font-size: 0.88rem; color: #CBD5E1; margin-top: 6px; line-height: 1.4; }
  .section-h { font-size: 1.1rem; font-weight: 700; color: #F1F5F9; margin: 14px 0 8px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def _load_model(model_path_str: str):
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

    wk_sched = fetch_schedule_range(
        wk_start, wk_end, cache_path=cfg.cache_dir / f"sched_wk_{snap.week}.parquet", cache_ttl_hours=1.0
    )
    nxt_sched = fetch_schedule_range(
        nxt_start, nxt_end, cache_path=cfg.cache_dir / f"sched_wk_{snap.week+1}.parquet", cache_ttl_hours=6.0
    )
    fut_sched = fetch_schedule_range(
        wk_start, po_end, cache_path=cfg.cache_dir / f"sched_ros_{snap.season}.parquet", cache_ttl_hours=12.0
    )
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


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_ros_and_rankings(league_id: str, week_override: int | None, model_path_str: str):
    cfg = load_config(league_id=league_id)
    snap, _, _, fut_sched, po_start, po_end = _load_snapshot_and_schedules(league_id, week_override)
    mdl = _load_model(model_path_str)
    logs = load_combined_game_logs(cfg)
    ros_df = compute_ros_valuations(
        history_df=logs,
        future_schedule_df=fut_sched,
        playoff_start_date=po_start,
        playoff_end_date=po_end,
        snapshot=snap,
        model=mdl,
        seed=cfg.seed,
    )
    client = SleeperClient(cache_dir=cfg.cache_dir)
    pr_df = simulate_league_season(
        snap,
        ros_df,
        client=client,
        n_sims=cfg.season_sims,
        seed=cfg.seed,
        use_healthy_only=False,
    )
    return ros_df, pr_df


@st.cache_data(ttl=1800, show_spinner=False)
def _load_manager_history(league_id: str) -> list[dict]:
    cfg = load_config(league_id=league_id)
    client = SleeperClient(cache_dir=cfg.cache_dir)
    return client.get_league_weekly_history(league_id)


def _win_gauge(win_prob: float) -> go.Figure:
    pct = round(win_prob * 100.0, 1)
    bar_color = "#22C55E" if pct >= 58 else ("#F59E0B" if pct >= 42 else "#EF4444")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 36, "color": "#F8FAFC"}},
            title={"text": "Matchup Win Odds", "font": {"size": 14, "color": "#94A3B8"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569"},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "#1E293B",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 42], "color": "rgba(239,68,68,0.14)"},
                    {"range": [42, 58], "color": "rgba(245,158,11,0.14)"},
                    {"range": [58, 100], "color": "rgba(34,197,94,0.14)"},
                ],
            },
        )
    )
    fig.update_layout(
        height=205,
        margin=dict(l=18, r=18, t=34, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0"},
    )
    return fig


def _explain_decision(d: dict, win_prob: float | None) -> tuple[str, str, str]:
    rec = str(d["recommendation"])
    cur = d["current_score"]
    ev_cut = float(d["ev_cutoff"])
    win_cut = float(d["win_opt_cutoff"]) if d["win_opt_cutoff"] is not None else ev_cut
    delta = d["win_prob_delta"]
    delta_txt = f"{delta*100:+.1f}% Win%" if delta is not None else ""
    wp_pct = (win_prob * 100.0) if win_prob is not None else 50.0

    if rec == "LOCK":
        if cur is not None and cur < ev_cut:
            why = (
                f"Lock <b>{cur:.1f}</b> ({delta_txt}). Pure EV prefers passing below <b>{ev_cut:.1f}</b>, "
                f"but at <b>{wp_pct:.0f}%</b> win odds your Win%-optimal floor drops to <b>{win_cut:.1f}</b> to protect the lead."
            )
        else:
            why = (
                f"Lock <b>{cur:.1f}</b> ({delta_txt}). Clears both your EV cutoff (<b>{ev_cut:.1f}</b>) "
                f"and Win%-optimal cutoff (<b>{win_cut:.1f}</b>) ahead of {html.escape(d['next_game'])} (proj <b>{d['next_pred']:.1f}</b>)."
            )
        return "call-lock", "pill-lock", why

    if cur is not None and cur >= ev_cut:
        why = (
            f"Pass <b>{cur:.1f}</b> ({delta_txt}). Even though it beats raw EV (<b>{ev_cut:.1f}</b>), "
            f"chasing ceiling in {html.escape(d['next_game'])} (proj <b>{d['next_pred']:.1f}</b>) raises your win odds."
        )
    else:
        why = (
            f"Pass <b>{cur:.1f}</b> ({delta_txt}). Next game {html.escape(d['next_game'])} projects <b>{d['next_pred']:.1f}</b> "
            f"(68% range {d['next_q16']:.1f}–{d['next_q84']:.1f}); target <b>{win_cut:.1f}+</b> to lock."
        )
    return "call-pass", "pill-pass", why


def main() -> None:
    cfg = load_config()

    with st.sidebar:
        st.header("⚙️ League Settings")
        league_id = st.text_input("Sleeper League ID", value=cfg.league_id)
        week_input = st.number_input("Week (0 = current)", min_value=0, max_value=26, value=0, step=1)
        week_override = None if week_input == 0 else int(week_input)

        if st.button("🔄 Refresh Live Data", width="stretch"):
            with st.spinner("Syncing ESPN boxscores & Sleeper state..."):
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
        st.divider()
        st.caption(
            f"**{snapshot.league_name}**\n\n"
            f"Week {snapshot.week} • {snapshot.num_teams} Teams\n\n"
            f"Playoffs Start: Week {snapshot.playoff_week_start} ({snapshot.playoff_teams} teams)"
        )

    if not cfg.model_path.exists():
        st.warning("Trained `v6` model artifact not found yet.")
        if st.button("Train v6 Model Now"):
            with st.spinner("Fetching enriched boxscores & training v6..."):
                run_fetch_data(cfg, include_prev_season=True, force_refresh=True)
                run_train(cfg)
                st.rerun()
        return

    model = _load_model(str(cfg.model_path))
    raw_df = load_combined_game_logs(cfg)

    # Top Hero Banner
    opp_label = f"vs {opp_team.display_name} ({opp_team.wins}-{opp_team.losses})" if opp_team else "Bye Week"
    st.markdown(
        f"""
        <div class="hero-banner">
          <div class="hero-title">🏀 {html.escape(snapshot.league_name)} — Week {snapshot.week} Command Center</div>
          <div class="hero-sub">
            <b>{html.escape(my_team.display_name)}</b> ({my_team.wins}-{my_team.losses}) {html.escape(opp_label)}
            &nbsp;•&nbsp; Powered by <code>v6</code> Minutes×Efficiency + Vegas + Skew DP
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Read interactive inline lock overrides stored in session_state
    override_state_key = f"locked_overrides_{league_id}_{snapshot.week}_{my_team.roster_id}"
    if override_state_key not in st.session_state:
        st.session_state[override_state_key] = {}
    locked_overrides: dict[str, bool] = st.session_state[override_state_key]

    with st.spinner("Running v6 correlated 40,000-trial simulation..."):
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
    ros_df, pr_df_default = _cached_ros_and_rankings(league_id, week_override, str(cfg.model_path))

    tab1, tab_guide, tab2, tab3, tab4, tab_hist, tab5, tab6 = st.tabs(
        [
            "🎯 Game-Day Center",
            "📖 Weekly Guide & Slate",
            "🌊 Waivers & Streaming",
            "🔁 Trade Machine & ROS",
            "🏆 Power Rankings",
            "📈 Manager History",
            "📋 Draft & ADP Analyzer",
            "🧪 Model Lab (v6)",
        ]
    )

    # ------------------------------------------------------------------ TAB 1
    with tab1:
        my_res = matchup["my"]
        opp_res = matchup["opp"]
        wp = matchup["win_prob"]
        margin = matchup["margin_mean"]

        g_col, k1, k2, k3 = st.columns([1.25, 1, 1, 1])
        with g_col:
            if wp is not None:
                st.plotly_chart(_win_gauge(wp), width="stretch", config={"displayModeBar": False})
            else:
                st.metric("Win Probability", "Bye Week")
        with k1:
            st.markdown(
                f"""<div class="kpi-card">
                  <div class="kpi-label">{html.escape(my_team.display_name)} Projected</div>
                  <div class="kpi-val">{my_res['mean']:.1f}</div>
                  <div class="kpi-sub">10th–90th: {my_res['p10']:.0f} – {my_res['p90']:.0f} (SD {my_res['sd']:.1f})</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with k2:
            if opp_res and opp_team:
                st.markdown(
                    f"""<div class="kpi-card">
                      <div class="kpi-label">{html.escape(opp_team.display_name)} Projected</div>
                      <div class="kpi-val">{opp_res['mean']:.1f}</div>
                      <div class="kpi-sub">10th–90th: {opp_res['p10']:.0f} – {opp_res['p90']:.0f} (SD {opp_res['sd']:.1f})</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
        with k3:
            if margin is not None:
                m_color = "#4ADE80" if margin >= 0 else "#F87171"
                st.markdown(
                    f"""<div class="kpi-card">
                      <div class="kpi-label">Expected Margin</div>
                      <div class="kpi-val" style="color:{m_color};">{margin:+.1f}</div>
                      <div class="kpi-sub">Across 40,000 correlated game sims</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

        # Plain-English Top Calls Right Now
        open_played = [d for d in matchup["decisions"] if d["status"] == "PLAYED_OPEN"]
        st.markdown('<div class="section-h">Your Top Lock-In Calls Right Now</div>', unsafe_allow_html=True)
        if open_played:
            # Sort PASS or tightest decisions first so high-leverage calls pop out
            sorted_calls = sorted(
                open_played,
                key=lambda x: (0 if x["recommendation"] == "PASS" else 1, abs(x["win_prob_delta"] or 0.0)),
            )
            cols_c = st.columns(2)
            for idx_c, d in enumerate(sorted_calls[:6]):
                c_cls, p_cls, why_html = _explain_decision(d, wp)
                delta_str = f"{d['win_prob_delta']*100:+.1f}%" if d["win_prob_delta"] is not None else ""
                with cols_c[idx_c % 2]:
                    st.markdown(
                        f"""<div class="call-card {c_cls}">
                          <div class="call-head">
                            <span><b>[{html.escape(d['slot'])}] {html.escape(d['player_name'])}</b> <span style="color:#94A3B8;">({html.escape(d['team'])})</span></span>
                            <span class="pill {p_cls}">{html.escape(d['recommendation'])} {html.escape(delta_str)}</span>
                          </div>
                          <div class="call-why">{why_html}</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )
        else:
            st.info("No open post-game Lock/Pass decisions right now — upcoming players are shown below.")

        # Interactive Inline What-If Lock Simulator
        h_col, t_col = st.columns([3.0, 1.2])
        h_col.markdown('<div class="section-h">Interactive Lock-In Decision Matrix (Toggle "Locked?" to Simulate)</div>', unsafe_allow_html=True)
        show_vegas_cols = t_col.toggle("Show Pred Min & Vegas O/U", value=False, key="t1_all_cols")
        if matchup["decisions"]:
            dec_rows = []
            for d in matchup["decisions"]:
                pid = d["player_id"]
                row_d = {
                    "player_id": pid,
                    "Locked?": bool(locked_overrides.get(pid, False)),
                    "Slot": d["slot"],
                    "Player": f"{d['player_name']} ({d['team']})",
                    "Cur": round(float(d["current_score"]), 1) if d["current_score"] is not None else None,
                    "Next Game": d["next_game"],
                    "Pred": round(float(d["next_pred"]), 1),
                    "EV Cut": round(float(d["ev_cutoff"]), 1),
                    "Win% Cut": round(float(d["win_opt_cutoff"]), 1) if d["win_opt_cutoff"] is not None else None,
                    "Call": d["recommendation"],
                    "Win% Δ": round(float(d["win_prob_delta"] * 100.0), 1) if d["win_prob_delta"] is not None else None,
                }
                if show_vegas_cols:
                    row_d["Min"] = round(float(d["next_min"]), 1)
                    row_d["O/U"] = round(float(d["vegas_total"]), 1)
                dec_rows.append(row_d)
            dec_df = pd.DataFrame(dec_rows)
            col_cfg_t1 = {
                "player_id": None,
                "Locked?": st.column_config.CheckboxColumn("Lock?", width="small", help="Check if you already locked this player in Sleeper"),
                "Slot": st.column_config.TextColumn("Slot", width="small", help="Lineup slot (PG, SG, G, SF, PF, F, C, UTIL, BN, IR)"),
                "Player": st.column_config.TextColumn("Player", pinned=True, help="Player name and NBA team"),
                "Cur": st.column_config.NumberColumn("Cur", format="%.1f", width="small", help="Latest played open FPTS (or currently locked score)"),
                "Next Game": st.column_config.TextColumn("Next Game", width="small", help="Next scheduled NBA game date and matchup"),
                "Pred": st.column_config.NumberColumn("Pred", format="%.1f", width="small", help="v6 model projected FPTS for next game"),
                "EV Cut": st.column_config.NumberColumn("EV Cut", format="%.1f", width="small", help="Minimum score needed to lock right now to maximize expected weekly points"),
                "Win% Cut": st.column_config.NumberColumn("Win% Cut", format="%.1f", width="small", help="Win-probability-optimal lock cutoff (considers matchup score vs opponent)"),
                "Call": st.column_config.TextColumn("Call", width="small", help="Recommended action: LOCK, PASS, UPCOMING, LOCKED, or OUT"),
                "Win% Δ": st.column_config.NumberColumn("Win% Δ", format="%+.1f%%", width="small", help="Estimated matchup win% swing from locking now vs waiting"),
            }
            if show_vegas_cols:
                col_cfg_t1["Min"] = st.column_config.NumberColumn("Min", format="%.1f", width="small", help="v6 Stage-1 projected minutes for next game")
                col_cfg_t1["O/U"] = st.column_config.NumberColumn("O/U", format="%.1f", width="small", help="Vegas Over/Under game total")
            edited = st.data_editor(
                dec_df,
                column_config=col_cfg_t1,
                disabled=[c for c in dec_df.columns if c != "Locked?"],
                width="stretch",
                hide_index=True,
                key=f"editor_{league_id}_{snapshot.week}",
            )
            new_ov = {
                str(r["player_id"]): True
                for _, r in edited.iterrows()
                if bool(r["Locked?"])
            }
            if new_ov != locked_overrides:
                st.session_state[override_state_key] = new_ov
                st.rerun()
            render_table_legend(
                st,
                [
                    ("Lock?", "Toggle checkbox to simulate already locking a player in Sleeper"),
                    ("Slot", "Fantasy lineup slot (BN/IR players are bench reserves)"),
                    ("Cur", "Current week score available to lock (or already locked)"),
                    ("Next Game", "Upcoming NBA game date and opponent"),
                    ("Pred", "v6 Minutes x Efficiency predicted FPTS for next game"),
                    ("EV Cut", "Expected-value lock threshold via Skew Dynamic Programming"),
                    ("Win% Cut", "Matchup-aware cutoff optimizing H2H win probability"),
                    ("Call", "DP recommendation given current score and opponent state"),
                    ("Win% Δ", "Matchup Win% change if you lock now rather than passing"),
                    ("Min / O/U", "Projected minutes and Vegas Over/Under total (when toggled)"),
                ],
                color_key="This matrix uses an interactive editor so Lock? checkboxes remain clickable; read-only tables below use dark-mode color gradients.",
            )

        # Score Distribution Histogram
        if opp_res and opp_team:
            fig_dist = go.Figure()
            fig_dist.add_trace(
                go.Histogram(x=my_res["total_draws"], name=my_team.display_name, marker_color="#38BDF8", opacity=0.68, nbinsx=55)
            )
            fig_dist.add_trace(
                go.Histogram(x=opp_res["total_draws"], name=opp_team.display_name, marker_color="#F97316", opacity=0.52, nbinsx=55)
            )
            fig_dist.add_vline(x=my_res["mean"], line_dash="dash", line_color="#38BDF8")
            fig_dist.add_vline(x=opp_res["mean"], line_dash="dash", line_color="#F97316")
            fig_dist.update_layout(
                barmode="overlay",
                title="Simulated Weekly Score Distributions",
                xaxis_title="Final Weekly FPTS",
                yaxis_title="Simulated Matchups",
                height=310,
                margin=dict(t=42, b=24, l=20, r=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.5)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_dist, width="stretch")

        with st.expander("📋 Full Optimal 9-Man Lineup & Bench Breakdown", expanded=False):
            roster_rows = []
            for pid in my_res["starter_ids"] + my_res["bench_ids"]:
                p = my_res["plans"][pid]
                roster_rows.append(
                    {
                        "Slot": p.slot,
                        "Player": p.player_name,
                        "Team": p.team,
                        "Injury": p.injury_status or "Healthy",
                        "Status": p.status,
                        "Sleeper Pts": round(p.sleeper_score, 1),
                        "Slot EV": round(p.ev_total, 1),
                        "Rem Games": len(p.remaining_games),
                    }
                )
            lineup_df = pd.DataFrame(roster_rows)
            lineup_styled = apply_table_gradients(
                lineup_df,
                seq_cols=["Slot EV", "Sleeper Pts", "Rem Games"],
                badge_cols=["Injury", "Status"],
            )
            st.dataframe(
                lineup_styled,
                column_config={
                    "Slot": st.column_config.TextColumn("Slot", width="small", help="Assigned optimal weekly lineup slot"),
                    "Player": st.column_config.TextColumn("Player", pinned=True, help="Player full name"),
                    "Team": st.column_config.TextColumn("Team", width="small", help="NBA team abbreviation"),
                    "Injury": st.column_config.TextColumn("Injury", width="small", help="Current Sleeper injury designation"),
                    "Status": st.column_config.TextColumn("Status", width="small", help="Slot state: LOCKED, PLAYED_OPEN, UPCOMING, or OUT"),
                    "Sleeper Pts": st.column_config.NumberColumn("Sleeper Pts", format="%.1f", width="small", help="Points already recorded or locked in Sleeper this week"),
                    "Slot EV": st.column_config.NumberColumn("Slot EV", format="%.1f", width="small", help="DP expected weekly points from this roster slot"),
                    "Rem Games": st.column_config.NumberColumn("Rem G", format="%d", width="small", help="Remaining NBA games this scoring week"),
                },
                width="stretch",
                hide_index=True,
            )
            render_table_legend(
                st,
                [
                    ("Slot", "Optimal starting or bench slot selected by the DP solver"),
                    ("Injury", "Sleeper availability tag (Healthy, DTD, Out, IR)"),
                    ("Status", "LOCKED (banked), PLAYED_OPEN (decision live), UPCOMING, or OUT"),
                    ("Sleeper Pts", "Actual fantasy points already logged in Sleeper this week"),
                    ("Slot EV", "Expected end-of-week contribution from this slot"),
                    ("Rem G", "Scheduled NBA games remaining for this player this week"),
                ],
                color_key="Blue → Emerald gradient = higher Sleeper Pts, Slot EV, and Rem Games; Injury/Status tinted semantically.",
            )

    # ------------------------------------------------------------------ TAB: WEEKLY GUIDE
    with tab_guide:
        guide = build_weekly_team_guide(
            snapshot=snapshot,
            matchup=matchup,
            ros_df=ros_df,
            rankings_df=pr_df_default,
            week_schedule_df=wk_sched,
        )
        tp = guide["team_profile"]
        pos = guide["posture"]
        guide_md = render_weekly_gameplan_md(guide)

        g_hdr_l, g_hdr_r = st.columns([3.5, 1.0])
        with g_hdr_l:
            tone_cls = "call-lock" if pos["tone"] == "favorable" else ("call-pass" if pos["tone"] == "underdog" else "call-stream")
            pill_cls = "pill-lock" if pos["tone"] == "favorable" else ("pill-pass" if pos["tone"] == "underdog" else "pill-stream")
            st.markdown(
                f"""<div class="call-card {tone_cls}">
                  <div class="call-head">
                    <b>Weekly Posture: {html.escape(pos['label'])}</b>
                    <span class="pill {pill_cls}">Week {guide['week']} Gameplan</span>
                  </div>
                  <div class="call-why">{html.escape(pos['advice'])}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with g_hdr_r:
            st.download_button(
                "⬇️ Download Guide (.md)",
                data=guide_md,
                file_name=f"weekly_guide_wk{guide['week']}_{my_team.display_name}.md",
                mime="text/markdown",
                width="stretch",
            )

        # Team Profile vs League Average
        st.markdown('<div class="section-h">Team Profile vs. League Average</div>', unsafe_allow_html=True)
        pk1, pk2, pk3, pk4 = st.columns(4)
        pk1.metric("Remaining Open Games", f"{tp['my_open_games']} yours", f"Opp: {tp['opp_open_games']} games")
        pk2.metric("Power Rank & Playoff%", f"#{tp['power_rank'] or '-'}", f"PO {tp['playoff_pct'] or 0:.0f}% | Title {tp['champ_pct'] or 0:.1f}%")
        pk3.metric("Top-3 Star Share", f"{tp['star_share_pct']:.1f}%", f"Lg Avg: {tp['league_star_share_pct']:.1f}%")
        pk4.metric("Injury Watch", f"{len(tp['injured_players'])} flagged", ", ".join(tp["injured_players"][:2]) if tp["injured_players"] else "Clean")

        pc_col, sum_col = st.columns([1.4, 1.0])
        with pc_col:
            pos_df = pd.DataFrame(tp["pos_comparison"])
            fig_pos = go.Figure()
            fig_pos.add_trace(go.Bar(y=pos_df["group"], x=pos_df["team_ev"], name=my_team.display_name, orientation="h", marker_color="#38BDF8"))
            fig_pos.add_trace(go.Bar(y=pos_df["group"], x=pos_df["league_avg_ev"], name="League Avg", orientation="h", marker_color="#475569"))
            fig_pos.update_layout(
                barmode="group",
                title="Positional & Bench Strength vs. League Average (Weekly EV)",
                height=265,
                margin=dict(t=38, b=20, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.5)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_pos, width="stretch")
        with sum_col:
            st.markdown(
                f"""<div class="kpi-card">
                  <div class="kpi-label">Roster Identity</div>
                  <div class="kpi-sub" style="margin-top:8px;">
                    <b>Strengths:</b> {html.escape(', '.join(tp['strengths']) if tp['strengths'] else 'Balanced across positions')}<br><br>
                    <b>Focus / Upgrade Areas:</b> {html.escape(', '.join(tp['focus_areas']) if tp['focus_areas'] else 'No major positional holes')}<br><br>
                    <b>Bench Avg EV:</b> {tp['bench_avg_ev']:.1f} FPTS/wk<br><br>
                    <b>Projected Total:</b> {guide['my_proj']:.1f} (10th–90th: {guide['my_range']})
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )

        # Day-by-Day Slate Walkthrough
        st.markdown('<div class="section-h">Day-by-Day Slate & Expectations</div>', unsafe_allow_html=True)
        if guide["daily_slate"]:
            day_labels = [f"{d['day_label']} ({d['my_starter_count']}g)" for d in guide["daily_slate"]]
            day_tabs = st.tabs(day_labels)
            for d_tab, d_obj in zip(day_tabs, guide["daily_slate"]):
                with d_tab:
                    st.caption(
                        f"**Leverage:** {d_obj['leverage']} • **Your Starters Playing:** {d_obj['my_starter_count']} • "
                        f"**Opponent Starters Playing:** {d_obj['opp_starter_count']}"
                    )
                    if d_obj["my_games"]:
                        my_day_df = pd.DataFrame(
                            [
                                {
                                    "Slot": g["slot"],
                                    "Player": f"{g['player_name']} ({g['team']})",
                                    "Matchup": g["matchup"],
                                    "Pred": g["pred"],
                                    "Floor–Ceil": g["floor_ceil"],
                                    "Min": g["pred_min"],
                                    "O/U": g["vegas_total"],
                                    "DvP": g["dvpm"],
                                    "Target": g["cutoff"],
                                    "Context": g["tags"],
                                }
                                for g in d_obj["my_games"]
                            ]
                        )
                        my_day_styled = apply_table_gradients(
                            my_day_df,
                            seq_cols=["Pred", "Min", "O/U", "DvP"],
                        )
                        st.dataframe(
                            my_day_styled,
                            column_config={
                                "Slot": st.column_config.TextColumn("Slot", width="small", help="Starting or bench roster slot"),
                                "Player": st.column_config.TextColumn("Player", pinned=True, help="Player name and NBA team"),
                                "Matchup": st.column_config.TextColumn("Matchup", width="small", help="Home/away NBA opponent"),
                                "Pred": st.column_config.NumberColumn("Pred", format="%.1f", width="small", help="v6 model predicted fantasy points"),
                                "Floor–Ceil": st.column_config.TextColumn("16%–84%", width="small", help="Conformal 16th-percentile floor to 84th-percentile ceiling"),
                                "Min": st.column_config.NumberColumn("Min", format="%.0f", width="small", help="Stage-1 projected minutes"),
                                "O/U": st.column_config.NumberColumn("O/U", format="%.1f", width="small", help="Vegas Over/Under game total"),
                                "DvP": st.column_config.NumberColumn("DvP", format="%.2f", width="small", help="Opponent Defense-vs-Position multiplier (>1.00 = softer defense)"),
                                "Target": st.column_config.TextColumn("DP Target", width="small", help="DP threshold to beat in order to lock after this game"),
                                "Context": st.column_config.TextColumn("Context", help="Situational tags (pace, rest, B2B, injuries, Vegas)"),
                            },
                            width="stretch",
                            hide_index=True,
                        )
                    if d_obj["opp_games"]:
                        with st.expander(f"👀 Opponent Starters on {d_obj['day_label']} ({len(d_obj['opp_games'])})", expanded=False):
                            opp_day_df = pd.DataFrame(
                                [
                                    {
                                        "Slot": g["slot"],
                                        "Opponent Player": f"{g['player_name']} ({g['team']})",
                                        "Matchup": g["matchup"],
                                        "Cur": g["current_score"],
                                        "Pred": g["pred"],
                                        "Floor–Ceil": g["floor_ceil"],
                                    }
                                    for g in d_obj["opp_games"]
                                ]
                            )
                            opp_day_styled = apply_table_gradients(
                                opp_day_df,
                                seq_cols=["Cur", "Pred"],
                            )
                            st.dataframe(
                                opp_day_styled,
                                column_config={
                                    "Slot": st.column_config.TextColumn("Slot", width="small", help="Opponent lineup slot"),
                                    "Opponent Player": st.column_config.TextColumn("Opponent", pinned=True, help="Opponent player name and NBA team"),
                                    "Matchup": st.column_config.TextColumn("Matchup", width="small", help="Home/away NBA opponent"),
                                    "Cur": st.column_config.NumberColumn("Cur", format="%.1f", width="small", help="Opponent player's current open or locked FPTS"),
                                    "Pred": st.column_config.NumberColumn("Pred", format="%.1f", width="small", help="v6 projected FPTS for today's game"),
                                    "Floor–Ceil": st.column_config.TextColumn("16%–84%", width="small", help="Conformal 16th-to-84th percentile range"),
                                },
                                width="stretch",
                                hide_index=True,
                            )
            render_table_legend(
                st,
                [
                    ("Pred", "v6 Minutes x Efficiency expected FPTS for that day's game"),
                    ("16%–84%", "Asymmetric conformal range (~1 SD floor to ~1 SD ceiling)"),
                    ("Min", "Stage-1 projected minutes incorporating rest/blowout/injuries"),
                    ("O/U", "Vegas Over/Under total (higher = faster pace/scoring environment)"),
                    ("DvP", "Opponent Defense-vs-Position multiplier (>1.00 boosts scoring)"),
                    ("DP Target", "Minimum FPTS needed in this game to Lock rather than pass"),
                    ("Context", "Key drivers behind tonight's projection and lock threshold"),
                ],
                color_key="Blue → Emerald gradient highlights higher Pred, Min, Vegas O/U, and DvP matchup boost.",
                title="ℹ️ Slate Column Legend & Color Key",
            )
        else:
            st.info("No remaining games left on this week's slate.")

        # Player-by-Player Per-Game Deep Dive
        st.markdown('<div class="section-h">Player-by-Player Per-Game Deep Dive</div>', unsafe_allow_html=True)
        p_scope = st.radio(
            "Show Players",
            ["Action Needed (Open / Upcoming Starters)", "All Starters", "Full Roster (Incl. Bench/IR)"],
            horizontal=True,
            key="guide_scope",
        )
        cards_filtered = guide["player_cards"]
        if p_scope.startswith("Action"):
            cards_filtered = [c for c in cards_filtered if c["is_starter"] and c["status"] in {"PLAYED_OPEN", "UPCOMING"}]
        elif p_scope == "All Starters":
            cards_filtered = [c for c in cards_filtered if c["is_starter"]]

        for c in cards_filtered:
            inj_tag = f" • {c['injury_status']}" if c["injury_status"] != "Healthy" else ""
            rec_str = c["recommendation"]
            p_cls = "pill-lock" if "LOCK" in rec_str else ("pill-pass" if "PASS" in rec_str else ("pill-inj" if c["status"] == "OUT" else "pill-stream"))
            c_cls = "call-lock" if "LOCK" in rec_str else ("call-pass" if "PASS" in rec_str else ("call-inj" if c["status"] == "OUT" else "call-stream"))
            st.markdown(
                f"""<div class="call-card {c_cls}">
                  <div class="call-head">
                    <span><b>[{html.escape(c['slot'])}] {html.escape(c['player_name'])}</b> <span style="color:#94A3B8;">({html.escape(c['team'])}{html.escape(inj_tag)}) • Cur: <b>{c['current_score']:.1f}</b> • Slot EV: <b>{c['ev_total']:.1f}</b></span></span>
                    <span class="pill {p_cls}">{html.escape(rec_str)}</span>
                  </div>
                  <div class="call-why">{html.escape(c['gameplan'])}</div>
                </div>""",
                unsafe_allow_html=True,
            )
            if c["games"]:
                g_df = pd.DataFrame(
                    [
                        {
                            "Game": g["label"],
                            "Pred": g["pred"],
                            "Floor (16%)": g["q16"],
                            "Ceil (84%)": g["q84"],
                            "Min": g["pred_min"],
                            "Vegas O/U": g["vegas_total"],
                            "Imp Team": g["implied_total"],
                            "DvP": g["dvpm"],
                            "Lock Cutoff": g["cutoff"],
                            "Context": g["tags"],
                        }
                        for g in c["games"]
                    ]
                )
                g_styled = apply_table_gradients(
                    g_df,
                    seq_cols=["Pred", "Min", "Vegas O/U", "Imp Team", "DvP"],
                )
                st.dataframe(
                    g_styled,
                    column_config={
                        "Game": st.column_config.TextColumn("Game", pinned=True, help="Remaining scheduled NBA game date and matchup"),
                        "Pred": st.column_config.NumberColumn("Pred", format="%.1f", width="small", help="v6 projected fantasy points"),
                        "Floor (16%)": st.column_config.NumberColumn("Floor", format="%.1f", width="small", help="Conformal 16th-percentile downside outcome"),
                        "Ceil (84%)": st.column_config.NumberColumn("Ceil", format="%.1f", width="small", help="Conformal 84th-percentile upside outcome"),
                        "Min": st.column_config.NumberColumn("Min", format="%.0f", width="small", help="Projected minutes played"),
                        "Vegas O/U": st.column_config.NumberColumn("O/U", format="%.1f", width="small", help="Vegas Over/Under game total"),
                        "Imp Team": st.column_config.NumberColumn("Imp Tm", format="%.1f", width="small", help="Player team's Vegas implied points scored"),
                        "DvP": st.column_config.NumberColumn("DvP", format="%.2f", width="small", help="Defense-vs-Position factor (>1.00 = favorable matchup)"),
                        "Lock Cutoff": st.column_config.TextColumn("DP Cut", width="small", help="Future expectation threshold: lock if game exceeds this number"),
                        "Context": st.column_config.TextColumn("Context", help="Situational flags (pace, rest, B2B, Vegas)"),
                    },
                    width="stretch",
                    hide_index=True,
                )

        if cards_filtered:
            render_table_legend(
                st,
                [
                    ("Pred / Floor / Ceil", "Expected FPTS with conformal 16th% downside and 84th% upside"),
                    ("Min", "Stage-1 predicted minutes"),
                    ("O/U / Imp Tm", "Vegas game Over/Under and player team's implied score"),
                    ("DvP", "Defense-vs-Position multiplier (>1.00 favors scoring)"),
                    ("DP Cut", "Lock threshold going into remaining future games on the slate"),
                ],
                color_key="Blue → Emerald shading marks stronger Pred, Min, Vegas environment, and DvP matchup.",
                title="ℹ️ Player Per-Game Deep-Dive Legend & Color Key",
            )

        if guide["opp_threats"]:
            with st.expander("🚨 Opponent Remaining Ceiling Threats", expanded=False):
                th_df = pd.DataFrame(
                    [
                        {
                            "Slot": t["slot"],
                            "Opponent": f"{t['player_name']} ({t['team']})",
                            "Status": t["status"],
                            "Cur": t["current_score"],
                            "Next Game": t["next_game"],
                            "Next Pred": t["next_pred"],
                            "Max Ceil": t["max_ceiling"],
                            "Slot EV": t["ev_total"],
                            "Rem G": t["rem_games"],
                        }
                        for t in guide["opp_threats"]
                    ]
                )
                th_styled = apply_table_gradients(
                    th_df,
                    seq_cols=["Max Ceil", "Slot EV", "Next Pred", "Cur"],
                    badge_cols=["Status"],
                )
                st.dataframe(
                    th_styled,
                    column_config={
                        "Slot": st.column_config.TextColumn("Slot", width="small", help="Opponent's lineup slot"),
                        "Opponent": st.column_config.TextColumn("Opponent", pinned=True, help="Opponent player and NBA team"),
                        "Status": st.column_config.TextColumn("Status", width="small", help="Slot state (PLAYED_OPEN, UPCOMING, etc.)"),
                        "Cur": st.column_config.NumberColumn("Cur", format="%.1f", width="small", help="Opponent's current un-locked/logged score"),
                        "Next Game": st.column_config.TextColumn("Next Game", width="small", help="Opponent player's next scheduled game"),
                        "Next Pred": st.column_config.NumberColumn("Next Pred", format="%.1f", width="small", help="v6 projected FPTS in next game"),
                        "Max Ceil": st.column_config.NumberColumn("Max Ceil", format="%.1f", width="small", help="Peak 84th-percentile single-game ceiling across remaining slate"),
                        "Slot EV": st.column_config.NumberColumn("Slot EV", format="%.1f", width="small", help="Opponent slot expected final weekly score"),
                        "Rem G": st.column_config.NumberColumn("Rem G", format="%d", width="small", help="Remaining games left for this opponent player"),
                    },
                    width="stretch",
                    hide_index=True,
                )
                render_table_legend(
                    st,
                    [
                        ("Cur", "Opponent's current open or logged score"),
                        ("Next Pred", "Projected score in their next game"),
                        ("Max Ceil", "Highest 84th-percentile ceiling remaining on their schedule"),
                        ("Slot EV", "Expected final Lock-In score for this opponent slot"),
                        ("Rem G", "Remaining games for the opponent player this week"),
                    ],
                    color_key="Blue → Emerald highlights the biggest opponent ceiling threats.",
                )

    # ------------------------------------------------------------------ TAB 2
    with tab2:
        st.markdown('<div class="section-h">Best Legal Waiver & Streaming Adds This Week</div>', unsafe_allow_html=True)
        with st.spinner("Scanning 150 active free agents with legal positional swaps..."):
            opp_draws = matchup["opp"]["total_draws"] if matchup["opp"] else None
            w_df = rank_waiver_targets(
                snapshot=snapshot,
                history_df=raw_df,
                week_schedule_df=wk_sched,
                next_week_schedule_df=nxt_sched,
                model=model,
                my_analysis=matchup["my"],
                opp_draws=opp_draws,
                n_sims=cfg.n_sims,
                seed=cfg.seed,
            )

        if len(w_df) > 0:
            top3 = w_df.head(3)
            w_cols = st.columns(3)
            for idx_w, r in enumerate(top3.itertuples(index=False)):
                wg_str = f"{r.win_pct_gain*100:+.2f}% Win%" if pd.notna(r.win_pct_gain) else f"{r.ev_gain:+.1f} EV"
                with w_cols[idx_w]:
                    st.markdown(
                        f"""<div class="call-card call-stream">
                          <div class="call-head">
                            <b>#{idx_w+1} {html.escape(str(r.player_name))} ({html.escape(str(r.team))})</b>
                            <span class="pill pill-stream">{html.escape(wg_str)}</span>
                          </div>
                          <div class="call-why">
                            Pos: <b>{html.escape(str(r.positions))}</b> • Rem EV: <b>{r.rem_week_ev:.1f}</b> ({r.rem_games}g) • Next Wk: <b>{r.next_week_ev:.1f}</b><br>
                            Replaces: <b>{html.escape(str(r.replaces))}</b><br>
                            <span style="color:#94A3B8;">{html.escape(str(r.tags))}</span>
                          </div>
                        </div>""",
                        unsafe_allow_html=True,
                    )

            f_w1, f_w2 = st.columns([2.5, 1.2])
            pos_filter = f_w1.radio("Filter Position", ["All", "Guard (PG/SG)", "Forward (SF/PF)", "Center (C)"], horizontal=True)
            show_sched = f_w2.toggle("Show full game schedule column", value=False, key="t2_all_cols")
            wf = w_df.copy()
            if pos_filter == "Guard (PG/SG)":
                wf = wf[wf["positions"].str.contains("PG|SG|G")]
            elif pos_filter == "Forward (SF/PF)":
                wf = wf[wf["positions"].str.contains("SF|PF|F")]
            elif pos_filter == "Center (C)":
                wf = wf[wf["positions"].str.contains("C")]

            wf_dict = {
                "Player": [f"{r.player_name} ({r.team})" for r in wf.itertuples(index=False)],
                "Pos": wf["positions"],
                "G": wf["rem_games"],
                "Rem EV": wf["rem_week_ev"],
                "EV +": wf["ev_gain"],
                "Next Wk": wf["next_week_ev"],
                "Win% +": (wf["win_pct_gain"] * 100.0).round(2) if wf["win_pct_gain"].notna().any() else np.nan,
                "Replaces": wf["replaces"],
                "Context": wf["tags"],
            }
            if show_sched:
                wf_dict["Schedule"] = wf["schedule"]
            wf_disp = pd.DataFrame(wf_dict)
            wf_styled = apply_table_gradients(
                wf_disp,
                diverging_cols=["EV +", "Win% +"],
                seq_cols=["Next Wk", "G"],
            )
            col_cfg_w = {
                "Player": st.column_config.TextColumn("Player", pinned=True, help="Free agent name and NBA team"),
                "Pos": st.column_config.TextColumn("Pos", width="small", help="Sleeper fantasy position eligibility"),
                "G": st.column_config.NumberColumn("G", format="%d", width="small", help="Remaining NBA games left this scoring week"),
                "Rem EV": st.column_config.ProgressColumn("Rem EV", min_value=0, max_value=float(max(30.0, wf["rem_week_ev"].max())), format="%.1f", width="small", help="Expected Lock-In points over this week's remaining games"),
                "EV +": st.column_config.NumberColumn("EV +", format="%+.1f", width="small", help="Net weekly EV gain after replacing your weakest legal roster spot"),
                "Next Wk": st.column_config.NumberColumn("Next Wk", format="%.1f", width="small", help="Projected Lock-In EV across next week's full NBA schedule"),
                "Win% +": st.column_config.NumberColumn("Win% +", format="%+.2f%%", width="small", help="Simulated H2H matchup win% boost from adding this player now"),
                "Replaces": st.column_config.TextColumn("Replaces", help="Current roster player this pickup upgrades via legal positional swap"),
                "Context": st.column_config.TextColumn("Context", help="Schedule/DvP/Vegas notes for the streaming window"),
            }
            if show_sched:
                col_cfg_w["Schedule"] = st.column_config.TextColumn("Schedule", help="Specific remaining game dates & matchups")
            st.dataframe(
                wf_styled,
                column_config=col_cfg_w,
                width="stretch",
                hide_index=True,
            )
            render_table_legend(
                st,
                [
                    ("G", "Remaining games left this week"),
                    ("Rem EV", "Projected Lock-In EV from those remaining games"),
                    ("EV +", "Net weekly EV improvement over the player they replace"),
                    ("Next Wk", "Projected Lock-In EV across next week's schedule (carryover value)"),
                    ("Win% +", "H2H matchup win probability gained by making the add now"),
                    ("Replaces", "Lowest-value legal swap candidate on your roster"),
                ],
                color_key="Emerald/Rose = positive vs negative EV + and Win% +; Blue → Emerald = higher Next Wk & G.",
            )
        else:
            st.info("No active waiver targets with remaining games found.")

    # ------------------------------------------------------------------ TAB 3
    with tab3:
        st.markdown('<div class="section-h">Trade Machine & Rest-of-Season / Playoff Valuations</div>', unsafe_allow_html=True)
        lens_trade = st.radio(
            "Valuation Mode",
            ["Injury-Adjusted ROS", "Healthy Only (No Injury Discount)"],
            horizontal=True,
            key="trade_lens",
        )
        use_healthy_trade = lens_trade.startswith("Healthy")

        col_a, col_b = st.columns(2)
        other_names = [n for n in team_names if n != my_team.display_name]
        partner_name = col_b.selectbox("Trade Partner", options=other_names)
        partner_team = snapshot.find_team_by_username(partner_name)

        def _label_map(pids):
            return {
                f"{snapshot.players_db[p].full_name} ({snapshot.players_db[p].team})"
                + (f" [{snapshot.players_db[p].injury_status}]" if snapshot.players_db[p].injury_status else ""): p
                for p in pids
                if p in snapshot.players_db
            }

        a_map = _label_map(my_team.players)
        b_map = _label_map(partner_team.players)
        give_a_lbls = col_a.multiselect(f"{my_team.display_name} sends:", options=list(a_map.keys()))
        give_b_lbls = col_b.multiselect(f"{partner_team.display_name} sends:", options=list(b_map.keys()))

        # Allow custom availability override for injured players in the trade
        selected_pids = [a_map[x] for x in give_a_lbls] + [b_map[x] for x in give_b_lbls]
        custom_health: dict[str, float] = {}
        inj_involved = [
            pid for pid in selected_pids
            if snapshot.players_db[pid].injury_status in {"Out", "IR", "OFS", "SUS", "DTD", "Doubtful", "Questionable"}
        ]
        if inj_involved and not use_healthy_trade:
            with st.expander("🩺 Adjust Return / Availability % for Injured Players in Trade", expanded=True):
                for pid in inj_involved:
                    info = snapshot.players_db[pid]
                    def_pct = int(default_ros_health_prob(info.injury_status) * 100)
                    pct = st.slider(
                        f"{info.full_name} ({info.injury_status}) ROS Availability %",
                        min_value=0,
                        max_value=96,
                        value=def_pct,
                        step=5,
                        key=f"hlth_{pid}",
                    )
                    custom_health[pid] = pct / 100.0

        if give_a_lbls or give_b_lbls:
            ros_eval_df = ros_df
            if custom_health:
                ros_eval_df = compute_ros_valuations(
                    history_df=raw_df,
                    future_schedule_df=fut_sched,
                    playoff_start_date=po_start,
                    playoff_end_date=po_end,
                    snapshot=snapshot,
                    model=model,
                    health_overrides=custom_health,
                    seed=cfg.seed,
                )
            res_t = evaluate_trade(
                team_a=my_team,
                team_b=partner_team,
                give_a_ids=[a_map[x] for x in give_a_lbls],
                give_b_ids=[b_map[x] for x in give_b_lbls],
                ros_df=ros_eval_df,
                snapshot=snapshot,
                use_healthy_only=use_healthy_trade,
            )
            tc1, tc2, tc3 = st.columns(3)
            tc1.metric(
                f"{my_team.display_name} Weekly EV Δ",
                f"{res_t['a_delta_weekly_ev']:+.2f}",
                f"Playoff Wks 22–24 Δ: {res_t['a_delta_playoff_ev']:+.2f}",
            )
            tc2.metric(
                f"{partner_team.display_name} Weekly EV Δ",
                f"{res_t['b_delta_weekly_ev']:+.2f}",
                f"Playoff Wks 22–24 Δ: {res_t['b_delta_playoff_ev']:+.2f}",
            )
            tc3.metric("Waiver Replacement Level", f"{res_t['replacement_weekly_ev']:.1f} / wk", res_t["mode"])

        st.markdown('<div class="section-h">Rest-of-Season Player Value Board (Healthy vs Injury-Adjusted)</div>', unsafe_allow_html=True)
        ros_head = ros_df.head(80)
        ros_disp = pd.DataFrame(
            {
                "Player": [f"{r.player_name} ({r.team})" for r in ros_head.itertuples(index=False)],
                "Status": ros_head["injury_status"],
                "Health %": ros_head["ros_health_pct"],
                "PG": ros_head["ros_pg_mu"],
                "Healthy/wk": ros_head["healthy_weekly_ev"],
                "Adj/wk": ros_head["weekly_lockin_ev"],
                "Inj Drag": ros_head["injury_discount_ev"],
                "PO/wk": ros_head["playoff_healthy_ev"] if use_healthy_trade else ros_head["playoff_weekly_ev"],
                "PO G": ros_head["playoff_games"],
            }
        )
        ros_styled = apply_table_gradients(
            ros_disp,
            diverging_cols=["Inj Drag"],
            seq_cols=["Health %", "PG", "Healthy/wk", "Adj/wk", "PO/wk", "PO G"],
            badge_cols=["Status"],
        )
        st.dataframe(
            ros_styled,
            column_config={
                "Player": st.column_config.TextColumn("Player", pinned=True, help="Player name and NBA team"),
                "Status": st.column_config.TextColumn("Status", width="small", help="Current injury status"),
                "Health %": st.column_config.NumberColumn("Hlth%", format="%.0f%%", width="small", help="Expected rest-of-season game availability %"),
                "PG": st.column_config.NumberColumn("PG", format="%.1f", width="small", help="Rest-of-season projected per-game FPTS when playing"),
                "Healthy/wk": st.column_config.NumberColumn("Hlth/wk", format="%.1f", width="small", help="Weekly Lock-In EV assuming 100% health"),
                "Adj/wk": st.column_config.NumberColumn("Adj/wk", format="%.1f", width="small", help="Injury-adjusted weekly Lock-In EV"),
                "Inj Drag": st.column_config.NumberColumn("Drag", format="%+.1f", width="small", help="Weekly EV lost to expected missed games (Adj/wk minus Healthy/wk)"),
                "PO/wk": st.column_config.NumberColumn("PO/wk", format="%.1f", width="small", help="Projected weekly Lock-In EV during Sleeper Playoffs (Wks 22–24)"),
                "PO G": st.column_config.NumberColumn("PO G", format="%d", width="small", help="Scheduled NBA games during Sleeper Playoffs"),
            },
            width="stretch",
            hide_index=True,
        )
        render_table_legend(
            st,
            [
                ("Hlth%", "Expected ROS availability % (adjustable for trade targets above)"),
                ("PG", "Projected per-game FPTS when active"),
                ("Hlth/wk", "Weekly Lock-In ceiling EV assuming full health"),
                ("Adj/wk", "Health-discounted expected weekly Lock-In value"),
                ("Drag", "Weekly Lock-In FPTS lost due to injury risk"),
                ("PO/wk & PO G", "Playoff schedule Lock-In EV and total playoff games (Wks 22–24)"),
            ],
            color_key="Blue → Emerald = higher ROS value/volume; Rose = steeper injury drag.",
        )

    # ------------------------------------------------------------------ TAB 4
    with tab4:
        st.markdown('<div class="section-h">League Power Rankings & Playoff Bracket Simulation (10,000 Seasons)</div>', unsafe_allow_html=True)
        po_lens = st.radio(
            "Roster Health Assumption",
            ["Injury-Adjusted ROS", "Healthy Ceiling (Everyone Healthy)"],
            horizontal=True,
            key="po_lens",
        )
        if po_lens.startswith("Healthy"):
            client = SleeperClient(cache_dir=cfg.cache_dir)
            with st.spinner("Simulating remaining regular season & 6-team playoffs..."):
                pr_df = simulate_league_season(
                    snapshot,
                    ros_df,
                    client=client,
                    n_sims=cfg.season_sims,
                    seed=cfg.seed,
                    use_healthy_only=True,
                )
        else:
            pr_df = pr_df_default

        p_cols = st.columns(3)
        for idx_p, r in enumerate(pr_df.head(3).itertuples(index=False)):
            with p_cols[idx_p]:
                st.markdown(
                    f"""<div class="kpi-card">
                      <div class="kpi-label">#{r.power_rank} Contender • {html.escape(str(r.record))}</div>
                      <div class="kpi-val">{html.escape(str(r.team))}</div>
                      <div class="kpi-sub">Title: <b>{r.champ_pct:.1f}%</b> • PO: <b>{r.playoff_pct:.0f}%</b> • Weekly EV: <b>{r.true_weekly_ev:.1f}</b></div>
                    </div>""",
                    unsafe_allow_html=True,
                )

        pr_disp = pd.DataFrame(
            {
                "Rank": pr_df["power_rank"],
                "Manager": pr_df["team"],
                "Record": pr_df["record"],
                "Weekly EV": pr_df["true_weekly_ev"],
                "Playoff EV": pr_df["playoff_weekly_ev"],
                "Proj Wins": pr_df["proj_wins"],
                "Playoff %": pr_df["playoff_pct"],
                "Top-2 Bye %": pr_df["bye_pct"],
                "Title %": pr_df["champ_pct"],
            }
        )
        pr_styled = apply_table_gradients(
            pr_disp,
            seq_cols=["Weekly EV", "Playoff EV", "Proj Wins"],
            reverse_cols=["Rank"],
        )
        st.dataframe(
            pr_styled,
            column_config={
                "Rank": st.column_config.NumberColumn("#", format="%d", width="small", help="Overall power rank (#1 = strongest championship profile)"),
                "Manager": st.column_config.TextColumn("Manager", pinned=True, help="Sleeper manager display name"),
                "Record": st.column_config.TextColumn("Rec", width="small", help="Current H2H win-loss record"),
                "Weekly EV": st.column_config.NumberColumn("Wk EV", format="%.1f", width="small", help="Projected weekly optimal Lock-In score across remaining regular season"),
                "Playoff EV": st.column_config.NumberColumn("PO EV", format="%.1f", width="small", help="Projected weekly optimal Lock-In score during Playoffs (Wks 22–24)"),
                "Proj Wins": st.column_config.NumberColumn("Proj W", format="%.1f", width="small", help="Mean simulated end-of-regular-season H2H wins"),
                "Playoff %": st.column_config.ProgressColumn("PO %", min_value=0, max_value=100, format="%.1f%%", width="small", help="Probability of making the 6-team playoffs"),
                "Top-2 Bye %": st.column_config.ProgressColumn("Bye %", min_value=0, max_value=100, format="%.1f%%", width="small", help="Probability of earning a Top-2 seed and First-Round Bye"),
                "Title %": st.column_config.ProgressColumn("Title %", min_value=0, max_value=100, format="%.1f%%", width="small", help="Championship win probability across 10,000 simulated seasons"),
            },
            width="stretch",
            hide_index=True,
        )
        render_table_legend(
            st,
            [
                ("#", "Composite power rank ordered by championship odds"),
                ("Wk EV / PO EV", "Roster expected weekly Lock-In output now vs Playoffs (Wks 22–24)"),
                ("Proj W", "Expected final regular-season wins"),
                ("PO % / Bye % / Title %", "Monte Carlo probabilities across 10,000 simulated seasons"),
            ],
            color_key="Blue → Emerald = top ranks (#1), highest Weekly/Playoff EV, and highest projected wins; bars show odds %.",
        )
        fig_pr = px.bar(
            pr_df,
            x="team",
            y=["playoff_pct", "bye_pct", "champ_pct"],
            barmode="group",
            title="Playoff, Top-2 Bye & Championship Probabilities (%)",
            labels={"value": "Probability (%)", "team": "Manager", "variable": "Outcome"},
        )
        fig_pr.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,0.5)")
        st.plotly_chart(fig_pr, width="stretch")

    # ------------------------------------------------------------------ TAB: MANAGER HISTORY
    with tab_hist:
        st.markdown('<div class="section-h">Holistic Historical Manager Rankings, Round-Robin All-Play & Lock-In Skill</div>', unsafe_allow_html=True)
        with st.spinner("Loading multi-season Sleeper matchup history..."):
            raw_hist = _load_manager_history(league_id)

        if not raw_hist:
            st.info("No completed historical weeks found yet for this league.")
        else:
            avail_seasons = sorted({str(r["season"]) for r in raw_hist}, reverse=True)
            scope_options = [f"Current Season ({avail_seasons[0]})"] + [
                f"Season {s}" for s in avail_seasons[1:]
            ] + ["All-Time Combined"]

            hc1, hc2 = st.columns([2.2, 1.0])
            scope_choice = hc1.radio("History Scope", scope_options, horizontal=True, key="hist_scope")
            incl_po = hc2.toggle("Include Playoff Weeks", value=False, key="hist_po")

            if scope_choice.startswith("Current"):
                s_filter = "current"
            elif scope_choice == "All-Time Combined":
                s_filter = "all"
            else:
                s_filter = scope_choice.replace("Season ", "").strip()

            mh = analyze_manager_history(
                raw_hist,
                season_filter=s_filter,
                include_playoffs=incl_po,
                history_df=raw_df,
                players_db=snapshot.players_db,
                scoring=snapshot.scoring_settings,
                roster_positions=snapshot.roster_positions,
            )
            sum_df = mh["summary_df"]
            wdf = mh["weekly_df"]
            mat_df = mh["matrix_df"]

            if len(sum_df) == 0:
                st.info("No weeks match the selected filter.")
            else:
                # Personal KPI Row
                me_row = sum_df[sum_df["manager"] == my_team.display_name]
                if len(me_row) > 0:
                    mr = me_row.iloc[0]
                    mk1, mk2, mk3, mk4, mk5 = st.columns(5)
                    mk1.metric("All-Play Rank & %", f"#{int(mr['allplay_rank'])} ({mr['allplay_win_pct']:.1f}%)", f"All-Play {mr['allplay_record']} | H2H {mr['h2h_record']}")
                    mk2.metric("Schedule Luck", f"{mr['schedule_luck_wins']:+.2f} W", f"Expected {mr['expected_h2h_wins']:.1f} W")
                    mk3.metric("Avg Scoring +/- SD", f"{mr['avg_fpts']:.1f} ± {mr['std_fpts']:.1f}", f"Norm 9-Slot: {mr['norm_weekly_fpts']:.1f} ({mr['fpts_per_slot']:.1f}/slot)")
                    if pd.notna(mr["lockin_skill_pct"]):
                        mk4.metric("Lock-In Skill Grade", f"{mr['lockin_grade']} ({mr['lockin_skill_pct']:.1f}%)", f"{mr['skill_vs_passive_wk']:+.1f} pts/wk vs Passive")
                        mk5.metric("Max Capture %", f"{mr['oracle_capture_pct']:.1f}%", f"Left {mr['pts_left_per_wk']:.1f}/wk | Perf {mr['perfect_lock_pct']:.0f}%")
                    else:
                        mk4.metric("Lineup Eff %", f"{mr['lineup_eff_pct']:.1f}%", f"Weekly Highs: {int(mr['weekly_highs'])}")
                        mk5.metric("Peak / Floor Week", f"{mr['high_week']:.1f} / {mr['low_week']:.1f}", f"Top-3 Wks: {int(mr['top3_weeks'])}")

                # Chart 1: Multi-Manager Trajectory OR Actual vs Theoretical Max
                traj_opts = [
                    "Cumulative All-Play Win%",
                    "Historical Power Rank (1 = Best)",
                    "Weekly FPTS",
                    "Actual vs Theoretical Max (Selected Team)",
                    "Normalized FPTS (9-Slot Equiv)",
                    "3-Week Rolling Avg FPTS",
                ]
                traj_metric = st.selectbox("Trajectory Metric", traj_opts, index=0, key="hist_traj")

                if traj_metric == "Actual vs Theoretical Max (Selected Team)":
                    sel_w = wdf[wdf["manager"] == my_team.display_name].dropna(subset=["oracle_max_pts"]).copy()
                    if len(sel_w) > 0:
                        fig_t = go.Figure()
                        fig_t.add_trace(go.Scatter(x=sel_w["period_label"], y=sel_w["oracle_max_pts"], name="Theoretical Oracle Max", mode="lines+markers", line=dict(color="#38BDF8", width=2.5, dash="dash")))
                        fig_t.add_trace(go.Scatter(x=sel_w["period_label"], y=sel_w["points"], name="Actual Lock-In Score", mode="lines+markers", fill="tonexty", fillcolor="rgba(56,189,248,0.12)", line=dict(color="#22C55E", width=3.5)))
                        fig_t.add_trace(go.Scatter(x=sel_w["period_label"], y=sel_w["passive_pts"], name="Passive Auto-Lock", mode="lines+markers", line=dict(color="#94A3B8", width=2, dash="dot")))
                        fig_t.update_layout(title=f"{my_team.display_name}: Actual Lock-In vs Theoretical Max & Passive", height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,0.5)", yaxis_title="Weekly FPTS")
                        st.plotly_chart(fig_t, width="stretch")
                    else:
                        st.info("Boxscore logs for Theoretical Max are available for 2025–26 and 2026–27 seasons.")
                else:
                    y_col_map = {
                        "Cumulative All-Play Win%": ("cum_allplay_pct", "All-Play Win %"),
                        "Historical Power Rank (1 = Best)": ("cum_power_rank", "All-Play Rank"),
                        "Weekly FPTS": ("points", "Weekly FPTS"),
                        "Normalized FPTS (9-Slot Equiv)": ("full_slot_equiv", "Normalized 9-Slot FPTS"),
                        "3-Week Rolling Avg FPTS": ("rolling_3wk_fpts", "3-Week Rolling Avg"),
                    }
                    y_c, y_t = y_col_map[traj_metric]
                    fig_t = go.Figure()
                    for mgr_name, mgrp in wdf.groupby("manager", sort=False):
                        is_me = mgr_name == my_team.display_name
                        fig_t.add_trace(
                            go.Scatter(
                                x=mgrp["period_label"],
                                y=mgrp[y_c],
                                name=mgr_name,
                                mode="lines+markers" if len(mgrp) <= 25 else "lines",
                                line=dict(width=4.0 if is_me else 1.8),
                                opacity=1.0 if is_me else 0.72,
                            )
                        )
                    fig_t.update_layout(
                        title=f"Manager Historical Trajectory — {traj_metric}",
                        yaxis_title=y_t,
                        height=380,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(17,24,39,0.5)",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    )
                    if traj_metric == "Historical Power Rank (1 = Best)":
                        fig_t.update_yaxes(autorange="reversed", dtick=1)
                    st.plotly_chart(fig_t, width="stretch")

                # Charts 2 & 3: Lock-In Skill / Volatility Quadrant + Schedule Luck
                q_l, q_r = st.columns(2)
                with q_l:
                    has_li = sum_df["lockin_skill_pct"].notna().any()
                    quad_mode = st.radio(
                        "Left Quadrant View",
                        ["Lock-In Skill vs Roster Ceiling", "Scoring vs Volatility (SD)"] if has_li else ["Scoring vs Volatility (SD)"],
                        horizontal=True,
                        key="hist_quad_mode",
                    )
                    if quad_mode == "Lock-In Skill vs Roster Ceiling" and has_li:
                        q_df = sum_df.dropna(subset=["lockin_skill_pct", "avg_oracle_max"])
                        fig_q1 = px.scatter(
                            q_df,
                            x="avg_oracle_max",
                            y="lockin_skill_pct",
                            text="manager",
                            color="allplay_win_pct",
                            color_continuous_scale="RdYlGn",
                            hover_data=["avg_fpts", "pts_left_per_wk", "skill_vs_passive_wk", "perfect_lock_pct", "lockin_grade"],
                            title="Lock-In Skill % vs Theoretical Roster Max",
                            labels={"avg_oracle_max": "Avg Theoretical Max (Roster Ceiling)", "lockin_skill_pct": "Lock-In Skill % (Upside Above Passive)", "allplay_win_pct": "All-Play %"},
                            height=370,
                        )
                        fig_q1.add_vline(x=float(q_df["avg_oracle_max"].mean()), line_dash="dash", line_color="#64748B")
                        fig_q1.add_hline(y=float(q_df["lockin_skill_pct"].mean()), line_dash="dash", line_color="#64748B")
                    else:
                        fig_q1 = px.scatter(
                            sum_df,
                            x="std_fpts",
                            y="norm_weekly_fpts",
                            text="manager",
                            color="allplay_win_pct",
                            color_continuous_scale="RdYlGn",
                            hover_data=["avg_fpts", "cv_pct", "fpts_per_slot", "high_week", "low_week"],
                            title="Normalized Weekly Scoring vs Volatility (Std Dev)",
                            labels={"std_fpts": "Weekly Std Dev (Volatility)", "norm_weekly_fpts": "Slot-Normalized Weekly FPTS", "allplay_win_pct": "All-Play %"},
                            height=370,
                        )
                        fig_q1.add_vline(x=float(sum_df["std_fpts"].mean()), line_dash="dash", line_color="#64748B")
                        fig_q1.add_hline(y=float(sum_df["norm_weekly_fpts"].mean()), line_dash="dash", line_color="#64748B")
                    fig_q1.update_traces(textposition="top center")
                    fig_q1.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,0.5)")
                    st.plotly_chart(fig_q1, width="stretch")

                with q_r:
                    fig_luck = px.scatter(
                        sum_df,
                        x="allplay_win_pct",
                        y="h2h_win_pct",
                        text="manager",
                        color="schedule_luck_wins",
                        color_continuous_scale="RdYlGn",
                        color_continuous_midpoint=0.0,
                        hover_data=["h2h_record", "allplay_record", "expected_h2h_wins", "schedule_luck_wins"],
                        title="Schedule Luck: Actual H2H Win% vs True All-Play Win%",
                        labels={"allplay_win_pct": "Round-Robin All-Play Win %", "h2h_win_pct": "Actual H2H Win %", "schedule_luck_wins": "Luck (W)"},
                        height=410,
                    )
                    fig_luck.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(color="#64748B", dash="dash"))
                    fig_luck.update_traces(textposition="top center")
                    fig_luck.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,0.5)")
                    st.plotly_chart(fig_luck, width="stretch")

                # Holistic Leaderboard Table (compact zero-scroll default + toggle)
                lh_l, lh_r = st.columns([3.0, 1.3])
                lh_l.markdown('<div class="section-h">Holistic Manager Leaderboard (Click Any Header to Sort)</div>', unsafe_allow_html=True)
                show_all_hist_cols = lh_r.toggle("Show all 21 stats columns", value=False, key="hist_all_cols")

                h_dict: dict[str, object] = {
                    "Rank": sum_df["allplay_rank"],
                    "Manager": sum_df["manager"],
                    "H2H": sum_df["h2h_record"],
                    "All-Play": sum_df["allplay_record"],
                    "AP %": sum_df["allplay_win_pct"],
                    "Luck (W)": sum_df["schedule_luck_wins"],
                    "Avg": sum_df["avg_fpts"],
                    "SD": sum_df["std_fpts"],
                    "Norm 9": sum_df["norm_weekly_fpts"],
                    "Oracle": sum_df["avg_oracle_max"],
                    "Capture %": sum_df["oracle_capture_pct"],
                    "Skill +/wk": sum_df["skill_vs_passive_wk"],
                    "Lock Grade": sum_df["lockin_grade"],
                }
                if show_all_hist_cols:
                    h_dict.update(
                        {
                            "Wks": sum_df["weeks_played"],
                            "H2H %": sum_df["h2h_win_pct"],
                            "Exp W": sum_df["expected_h2h_wins"],
                            "CV %": sum_df["cv_pct"],
                            "Act Slots": sum_df["avg_active_slots"],
                            "FPTS/Slot": sum_df["fpts_per_slot"],
                            "NBA G/wk": sum_df["avg_nba_games_wk"],
                            "FPTS/NBA G": sum_df["fpts_per_nba_game"],
                            "Left/wk": sum_df["pts_left_per_wk"],
                            "Skill %": sum_df["lockin_skill_pct"],
                            "Perf Lock %": sum_df["perfect_lock_pct"],
                            "Dud Trap %": sum_df["dud_trap_pct"],
                            "Lineup Eff %": sum_df["lineup_eff_pct"],
                            "Best Wk": sum_df["high_week"],
                            "Worst Wk": sum_df["low_week"],
                            "#1 Wks": sum_df["weekly_highs"],
                        }
                    )

                h_disp = pd.DataFrame(h_dict)
                h_styled = apply_table_gradients(
                    h_disp,
                    diverging_cols=["Luck (W)", "Skill +/wk"],
                    seq_cols=[
                        "Avg", "Norm 9", "Oracle", "Capture %",
                        "H2H %", "Exp W", "Act Slots", "FPTS/Slot",
                        "NBA G/wk", "FPTS/NBA G", "Skill %",
                        "Perf Lock %", "Lineup Eff %", "Best Wk", "Worst Wk", "#1 Wks",
                    ],
                    reverse_cols=["Rank", "Left/wk", "Dud Trap %"],
                    badge_cols=["Lock Grade"],
                )
                col_cfg_h = {
                    "Rank": st.column_config.NumberColumn("#", format="%d", width="small", help="Round-Robin All-Play rank (#1 = best against every opponent weekly)"),
                    "Manager": st.column_config.TextColumn("Manager", pinned=True, help="Manager display name"),
                    "H2H": st.column_config.TextColumn("H2H", width="small", help="Actual Head-to-Head record across selected window"),
                    "All-Play": st.column_config.TextColumn("All-Play", width="small", help="Round-robin record if playing every other team every week"),
                    "AP %": st.column_config.ProgressColumn("AP %", min_value=0, max_value=100, format="%.1f%%", width="small", help="All-Play win percentage (schedule-neutral team strength)"),
                    "Luck (W)": st.column_config.NumberColumn("Luck", format="%+.2f", width="small", help="Actual H2H Wins minus Expected H2H Wins from All-Play % (+ = lucky schedule)"),
                    "Avg": st.column_config.NumberColumn("Avg", format="%.1f", width="small", help="Mean actual weekly fantasy points scored"),
                    "SD": st.column_config.NumberColumn("SD", format="%.1f", width="small", help="Weekly score standard deviation (week-to-week volatility)"),
                    "Norm 9": st.column_config.NumberColumn("Norm 9", format="%.1f", width="small", help="Weekly points normalized to 9 active starter slots"),
                    "Oracle": st.column_config.NumberColumn("Oracle", format="%.1f", width="small", help="Theoretical maximum weekly score if manager always locked each player's highest-scoring game of the week"),
                    "Capture %": st.column_config.NumberColumn("Cap %", format="%.1f%%", width="small", help="Actual weekly points divided by Theoretical Oracle Max %"),
                    "Skill +/wk": st.column_config.NumberColumn("vs Pass", format="%+.1f", width="small", help="Weekly Lock-In points gained vs passively taking each starter's final game of the week"),
                    "Lock Grade": st.column_config.TextColumn("Skill", width="small", help="Lock-In decision skill letter grade relative to league peers"),
                }
                if show_all_hist_cols:
                    col_cfg_h.update(
                        {
                            "Wks": st.column_config.NumberColumn("Wks", format="%d", width="small", help="Completed scoring weeks included"),
                            "H2H %": st.column_config.NumberColumn("H2H %", format="%.1f%%", width="small", help="Actual H2H win percentage"),
                            "Exp W": st.column_config.NumberColumn("Exp W", format="%.1f", width="small", help="Expected wins given All-Play % across weeks played"),
                            "CV %": st.column_config.NumberColumn("CV %", format="%.1f%%", width="small", help="Coefficient of variation (SD / Avg x 100)"),
                            "Act Slots": st.column_config.NumberColumn("Slots", format="%.1f", width="small", help="Average active starter slots per week (detects injuries/empties)"),
                            "FPTS/Slot": st.column_config.NumberColumn("/Slot", format="%.1f", width="small", help="Average points scored per active starter slot"),
                            "NBA G/wk": st.column_config.NumberColumn("NBA G", format="%.1f", width="small", help="Total eligible NBA games across active starters per week"),
                            "FPTS/NBA G": st.column_config.NumberColumn("/NBA G", format="%.1f", width="small", help="Locked points divided by total NBA schedule volume"),
                            "Left/wk": st.column_config.NumberColumn("Left", format="%.1f", width="small", help="Weekly points left on the table vs Oracle Max"),
                            "Skill %": st.column_config.NumberColumn("Skill %", format="%.1f%%", width="small", help="Fraction of Oracle vs Passive upside gap captured by manager"),
                            "Perf Lock %": st.column_config.NumberColumn("Perf %", format="%.0f%%", width="small", help="% of starter-weeks where manager locked the player's true weekly best game"),
                            "Dud Trap %": st.column_config.NumberColumn("Dud %", format="%.0f%%", width="small", help="% of multi-game starter-weeks where manager locked the player's worst game"),
                            "Lineup Eff %": st.column_config.NumberColumn("Eff %", format="%.1f%%", width="small", help="Actual points / best possible 9-slot bench-included optimal lineup %"),
                            "Best Wk": st.column_config.NumberColumn("Best", format="%.1f", width="small", help="Highest single-week score"),
                            "Worst Wk": st.column_config.NumberColumn("Worst", format="%.1f", width="small", help="Lowest single-week score"),
                            "#1 Wks": st.column_config.NumberColumn("#1s", format="%d", width="small", help="Number of weeks leading the entire league in scoring"),
                        }
                    )
                st.dataframe(h_styled, column_config=col_cfg_h, width="stretch", hide_index=True)
                render_table_legend(
                    st,
                    [
                        ("AP % & Luck", "All-Play Win% = schedule-free strength vs everyone weekly; Luck = Actual W minus Expected W"),
                        ("SD & Norm 9", "SD = weekly volatility; Norm 9 = points normalized to a full 9-slot lineup"),
                        ("Oracle & Cap %", "Oracle = theoretical hindsight max if always picking each player's peak game; Cap % = Actual / Oracle"),
                        ("vs Pass & Left", "vs Pass = pts gained over passively taking final games; Left = Oracle pts missed per week"),
                        ("Perf % & Dud %", "Perf % = % of starter-weeks locking the true #1 game; Dud % = % locking the worst game (lower is better)"),
                        ("Eff %", "Starter selection efficiency vs optimal 9-man lineup including bench"),
                    ],
                    color_key="Emerald/Rose = positive vs negative Luck & Skill +/wk; Blue → Emerald = higher Avg, Norm 9, Oracle, Cap % & Perf % (reverse for Rank, Left/wk, Dud Trap %).",
                )

                # Pairwise Round-Robin Head-to-Head Matrix
                with st.expander("🔥 Round-Robin Head-to-Head Matrix (Row Manager Win% vs Column Manager)", expanded=True):
                    fig_mat = px.imshow(
                        mat_df,
                        text_auto=".0f",
                        color_continuous_scale="RdYlGn",
                        zmin=0,
                        zmax=100,
                        aspect="auto",
                        labels=dict(x="Opponent", y="Manager", color="Win %"),
                    )
                    fig_mat.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_mat, width="stretch")

    # ------------------------------------------------------------------ TAB 5
    with tab5:
        st.markdown('<div class="section-h">3-Lens Draft & ADP Analyzer (Healthy Talent vs Injury Drag vs Combined WAR)</div>', unsafe_allow_html=True)
        with st.spinner("Loading Sleeper draft picks, redraft ADP & actuals..."):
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
            rep_level = da["summary"].get("replacement_weekly_ev", 18.5)

            my_grade = grades_df[grades_df["manager"] == my_team.display_name]
            if len(my_grade) > 0:
                mg = my_grade.iloc[0]
                dc1, dc2, dc3, dc4, dc5 = st.columns(5)
                dc1.metric("Combined Draft Grade", str(mg["grade"]), f"Rank #{int(mg['draft_rank'])} | WAR {mg['combined_surplus_fpts']:+.1f}")
                dc2.metric("Healthy Talent Grade", str(mg["healthy_grade"]), f"{mg['healthy_surplus_wk_avg']:+.2f} FPTS/wk")
                dc3.metric("Roster Availability", f"{mg['avg_availability_pct']:.1f}%", f"Injury Drag: {mg['total_injury_drag_fpts']:+.1f}")
                dc4.metric("Best Combined Steal", mg["best_steal"].split(" (")[0], mg["best_steal"].split(" (", 1)[1].rstrip(")"))
                dc5.metric("Best When Healthy", mg["healthiest_hit"].split(" (")[0], mg["healthiest_hit"].split(" (", 1)[1].rstrip(")"))

            st.caption(
                f"Waiver Replacement Level = **{rep_level:.1f} Lock-In FPTS/wk**. "
                f"Missed weeks are backfilled with replacement value `R` in Combined WAR so injuries don't masquerade as `0.0`-pt talent busts."
            )

            lens_mode = st.radio(
                "Evaluation Lens",
                [
                    "Combined (Replacement-Adjusted WAR)",
                    "Healthy Talent Only (Without Injury)",
                    "Raw Unadjusted Total",
                ],
                horizontal=True,
            )

            c_left, c_right = st.columns(2)
            with c_left:
                quad_df = picks_df.dropna(subset=["healthy_surplus_wk"]).copy()
                fig_q = px.scatter(
                    quad_df,
                    x="availability_pct",
                    y="healthy_surplus_wk",
                    color="verdict",
                    hover_data=["player_name", "drafted_by", "pick_no", "adp_std", "healthy_weekly_avg", "injury_drag_fpts"],
                    title="Injury vs Talent Quadrant (Who's Hurt vs Who's Struggling?)",
                    labels={"availability_pct": "Availability (% of Weeks Played)", "healthy_surplus_wk": "Healthy Talent Surplus (FPTS/wk vs Pick Curve)"},
                    height=410,
                )
                fig_q.add_hline(y=0.0, line_dash="dash", line_color="#64748B")
                fig_q.add_vline(x=60.0, line_dash="dash", line_color="#64748B")
                fig_q.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,0.5)")
                st.plotly_chart(fig_q, width="stretch")

            with c_right:
                x_axis_mode = st.radio("X-Axis", ["Draft Pick #", "Sleeper ADP"], horizontal=True, key="draft_x")
                x_col = "pick_no" if x_axis_mode == "Draft Pick #" else "adp_std"
                if lens_mode.startswith("Combined"):
                    y_col, exp_col, c_col, y_lbl = "effective_total_fpts", "expected_effective_total", "combined_surplus_fpts", "Combined Effective FPTS (Actual + Replacement)"
                elif lens_mode.startswith("Healthy"):
                    y_col, exp_col, c_col, y_lbl = "healthy_weekly_avg", "expected_healthy_weekly", "healthy_surplus_wk", "Healthy Weekly Lock-In Avg"
                else:
                    y_col, exp_col, c_col, y_lbl = "total_lockin_fpts", "expected_total_lockin", "raw_total_surplus_fpts", "Raw Total Lock-In FPTS"

                plot_df = picks_df.dropna(subset=[x_col, y_col]).copy()
                fig_d = px.scatter(
                    plot_df,
                    x=x_col,
                    y=y_col,
                    color=c_col,
                    color_continuous_scale="RdYlGn",
                    color_continuous_midpoint=0.0,
                    hover_data=["player_name", "team", "drafted_by", "pick_no", "adp_std", "availability_pct", "verdict"],
                    title=f"{y_lbl} vs {x_axis_mode}",
                    labels={x_col: x_axis_mode, y_col: y_lbl, c_col: "Surplus"},
                    height=370,
                )
                if x_col == "pick_no":
                    curve_df = picks_df.sort_values("pick_no")
                    fig_d.add_trace(
                        go.Scatter(
                            x=curve_df["pick_no"],
                            y=curve_df[exp_col],
                            mode="lines",
                            name="Expected Curve",
                            line=dict(color="#38BDF8", width=2.5, dash="dash"),
                        )
                    )
                fig_d.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,0.5)")
                st.plotly_chart(fig_d, width="stretch")

            st.markdown('<div class="section-h">Manager Draft Report Cards</div>', unsafe_allow_html=True)
            g_disp = pd.DataFrame(
                {
                    "Rank": grades_df["draft_rank"],
                    "Manager": grades_df["manager"],
                    "Grade": grades_df["grade"],
                    "Healthy": grades_df["healthy_grade"],
                    "WAR +/-": grades_df["combined_surplus_fpts"],
                    "Hlth/wk": grades_df["healthy_surplus_wk_avg"],
                    "Avail %": grades_df["avg_availability_pct"],
                    "Inj Drag": grades_df["total_injury_drag_fpts"],
                    "Hit %": grades_df["hit_rate_pct"],
                    "Best Steal": grades_df["best_steal"],
                    "Biggest Miss": grades_df["biggest_bust"],
                }
            )
            g_styled = apply_table_gradients(
                g_disp,
                diverging_cols=["WAR +/-", "Hlth/wk", "Inj Drag"],
                seq_cols=["Hit %"],
                reverse_cols=["Rank"],
                badge_cols=["Grade", "Healthy"],
            )
            st.dataframe(
                g_styled,
                column_config={
                    "Rank": st.column_config.NumberColumn("#", format="%d", width="small", help="Draft grade rank by Combined Replacement-Adjusted WAR +/-"),
                    "Manager": st.column_config.TextColumn("Manager", pinned=True, help="Manager who executed the draft"),
                    "Grade": st.column_config.TextColumn("Grade", width="small", help="Overall draft grade (Replacement-Adjusted WAR combining talent + health)"),
                    "Healthy": st.column_config.TextColumn("Healthy", width="small", help="Talent-only draft grade ignoring missed games from injury"),
                    "WAR +/-": st.column_config.NumberColumn("WAR +/-", format="%+.1f", width="small", help="Total surplus vs pick curve after backfilling missed weeks at replacement level"),
                    "Hlth/wk": st.column_config.NumberColumn("Hlth/wk", format="%+.2f", width="small", help="Average per-pick surplus FPTS/wk while players were active"),
                    "Avail %": st.column_config.ProgressColumn("Avail %", min_value=0, max_value=100, format="%.0f%%", width="small", help="Average % of league weeks drafted players were active"),
                    "Inj Drag": st.column_config.NumberColumn("Inj Drag", format="%+.1f", width="small", help="Cumulative FPTS lost from drafted players missing weeks above replacement"),
                    "Hit %": st.column_config.NumberColumn("Hit %", format="%.0f%%", width="small", help="% of drafted picks delivering >=0 combined surplus vs pick expectation"),
                    "Best Steal": st.column_config.TextColumn("Best Steal", help="Draft pick with highest Combined WAR surplus"),
                    "Biggest Miss": st.column_config.TextColumn("Biggest Miss", help="Draft pick with largest Combined WAR deficit"),
                },
                width="stretch",
                hide_index=True,
            )
            render_table_legend(
                st,
                [
                    ("Grade / WAR +/-", "Combined draft value replacing missed weeks with waiver replacement R (injuries aren't scored as 0-pt busts)"),
                    ("Healthy / Hlth/wk", "Talent-only draft evaluation measured only across weeks players actually played"),
                    ("Avail % / Inj Drag", "Roster durability % and cumulative opportunity cost lost to injuries"),
                    ("Hit %", "Percentage of draft picks beating draft-slot expectations"),
                ],
                color_key="Emerald/Rose = positive vs negative WAR +/-, Hlth/wk & Inj Drag; Blue → Emerald = Hit % and top Rank; Grades tinted semantically.",
            )

            dh_col, dt_col = st.columns([3.0, 1.3])
            dh_col.markdown('<div class="section-h">Pick-by-Pick Draft & ADP Explorer (Click Any Column Header to Sort)</div>', unsafe_allow_html=True)
            show_all_draft_cols = dt_col.toggle("Show all 19 stats columns", value=False, key="t5_all_cols")

            f1, f2, f3, f4 = st.columns([1.1, 1.1, 1.0, 1.3])
            mgr_filter = f1.multiselect("Manager", options=sorted(picks_df["drafted_by"].unique()))
            verd_filter = f2.multiselect("Cause Verdict", options=sorted(picks_df["verdict"].unique()))
            max_r = int(picks_df["round"].max()) if len(picks_df) else 14
            rnd_range = f3.slider("Rounds", min_value=1, max_value=max(1, max_r), value=(1, max(1, max_r)))
            sort_preset = f4.selectbox(
                "Quick Sort Preset",
                options=[
                    "ADP Order (Default)",
                    "Draft Pick Order",
                    "Actual Rank Now (Best First)",
                    "Biggest Risers vs ADP (+)",
                    "Biggest Fallers vs ADP (-)",
                    "Biggest Steals vs Pick (+)",
                    "Biggest Misses vs Pick (-)",
                ],
                index=0,
            )

            filt = picks_df[(picks_df["round"] >= rnd_range[0]) & (picks_df["round"] <= rnd_range[1])].copy()
            if mgr_filter:
                filt = filt[filt["drafted_by"].isin(mgr_filter)]
            if verd_filter:
                filt = filt[filt["verdict"].isin(verd_filter)]

            if lens_mode.startswith("Combined"):
                rank_col, adp_diff_col, pick_diff_col, lens_surp_col = (
                    "actual_rank_combined",
                    "rank_vs_adp_combined",
                    "rank_vs_pick_combined",
                    "combined_surplus_fpts",
                )
            elif lens_mode.startswith("Healthy"):
                rank_col, adp_diff_col, pick_diff_col, lens_surp_col = (
                    "actual_rank_healthy",
                    "rank_vs_adp_healthy",
                    "rank_vs_pick_healthy",
                    "healthy_surplus_wk",
                )
            else:
                rank_col, adp_diff_col, pick_diff_col, lens_surp_col = (
                    "actual_rank_lockin",
                    "rank_vs_adp_raw",
                    "rank_vs_pick_raw",
                    "raw_total_surplus_fpts",
                )

            p_dict: dict[str, object] = {
                "ADP": filt["adp_std"],
                "Actual Rank": filt[rank_col],
                "vs ADP": filt[adp_diff_col],
                "Pick #": filt["pick_no"],
                "Rd.Pk": filt["round_pick"],
                "Player": [f"{r.player_name} ({r.team})" for r in filt.itertuples(index=False)],
                "Drafted By": filt["drafted_by"],
                "Avail %": filt["availability_pct"],
                "Healthy/wk": filt["healthy_weekly_avg"],
                "Surplus": filt[lens_surp_col],
                "Verdict": filt["verdict"],
            }
            if show_all_draft_cols:
                p_dict["Current Owner"] = filt["current_owner"]
                p_dict["Pick vs ADP"] = filt["draft_vs_adp"]
                p_dict["vs Pick"] = filt[pick_diff_col]
                p_dict["GP"] = filt["games_played"]
                p_dict["Avg FPTS"] = filt["avg_fpts"]
                p_dict["Proj FPTS"] = filt["preseason_proj_fpts"]
                p_dict["Healthy +/-/wk"] = filt["healthy_surplus_wk"]
                p_dict["Injury Drag"] = filt["injury_drag_fpts"]
                p_dict["Combined Surplus"] = filt["combined_surplus_fpts"]

            p_disp = pd.DataFrame(p_dict)
            sort_spec = {
                "ADP Order (Default)": ("ADP", True),
                "Draft Pick Order": ("Pick #", True),
                "Actual Rank Now (Best First)": ("Actual Rank", True),
                "Biggest Risers vs ADP (+)": ("vs ADP", False),
                "Biggest Fallers vs ADP (-)": ("vs ADP", True),
                "Biggest Steals vs Pick (+)": ("Surplus", False),
                "Biggest Misses vs Pick (-)": ("Surplus", True),
            }[sort_preset]
            p_disp = p_disp.sort_values(sort_spec[0], ascending=sort_spec[1], na_position="last").reset_index(drop=True)

            p_styled = apply_table_gradients(
                p_disp,
                diverging_cols=["vs ADP", "Surplus", "Pick vs ADP", "vs Pick", "Healthy +/-/wk", "Injury Drag", "Combined Surplus"],
                seq_cols=["Healthy/wk", "Avg FPTS", "Proj FPTS", "GP"],
                reverse_cols=["ADP", "Actual Rank", "Pick #"],
                badge_cols=["Verdict"],
            )
            col_cfg_t5 = {
                "ADP": st.column_config.NumberColumn("ADP", format="%.1f", width="small", help="Sleeper preseason redraft ADP"),
                "Actual Rank": st.column_config.NumberColumn("Rank", format="%.0f", width="small", help="Actual player rank under the selected Evaluation Lens"),
                "vs ADP": st.column_config.NumberColumn("vs ADP", format="%+.1f", width="small", help="ADP minus Actual Rank (Positive = outperforming ADP)"),
                "Pick #": st.column_config.NumberColumn("Pick", format="%d", width="small", help="Overall draft pick number in this league"),
                "Rd.Pk": st.column_config.TextColumn("Rd.Pk", width="small", help="Round and pick-in-round notation (e.g. 1.9 = Round 1 Pick 9)"),
                "Player": st.column_config.TextColumn("Player", pinned=True, help="Drafted player and NBA team"),
                "Drafted By": st.column_config.TextColumn("Drafted By", width="small", help="Manager who drafted this player"),
                "Avail %": st.column_config.ProgressColumn("Avail %", min_value=0, max_value=100, format="%.0f%%", width="small", help="% of league weeks with at least 1 active game"),
                "Healthy/wk": st.column_config.NumberColumn("Hlth/wk", format="%.1f", width="small", help="Weekly Lock-In FPTS average during active weeks only"),
                "Surplus": st.column_config.NumberColumn("Surplus", format="%+.1f", width="small", help="Value above/below draft pick expectation curve under selected Lens"),
                "Verdict": st.column_config.TextColumn("Verdict", width="small", help="Cause diagnosis separating Healthy Talent from Injury Drag"),
            }
            if show_all_draft_cols:
                col_cfg_t5.update(
                    {
                        "Current Owner": st.column_config.TextColumn("Owner", width="small", help="Manager currently holding this player (or Waivers)"),
                        "Pick vs ADP": st.column_config.NumberColumn("Pick vs ADP", format="%+.1f", width="small", help="Draft Pick # minus ADP (- = reached early, + = fell to you)"),
                        "vs Pick": st.column_config.NumberColumn("vs Pick", format="%+.1f", width="small", help="Draft Pick # minus Actual Rank (+ = beat draft slot)"),
                        "GP": st.column_config.NumberColumn("GP", format="%d", width="small", help="NBA games played this season"),
                        "Avg FPTS": st.column_config.NumberColumn("Avg FPTS", format="%.1f", width="small", help="Per-game fantasy point average"),
                        "Proj FPTS": st.column_config.NumberColumn("Proj FPTS", format="%.1f", width="small", help="Preseason Sleeper projected FPTS"),
                        "Healthy +/-/wk": st.column_config.NumberColumn("Hlth +/-/wk", format="%+.1f", width="small", help="Healthy weekly Lock-In surplus vs pick expectation"),
                        "Injury Drag": st.column_config.NumberColumn("Inj Drag", format="%+.1f", width="small", help="Total FPTS lost to missed weeks above replacement level"),
                        "Combined Surplus": st.column_config.NumberColumn("WAR +/-", format="%+.1f", width="small", help="Total replacement-adjusted WAR surplus vs pick curve"),
                    }
                )
            st.dataframe(p_styled, column_config=col_cfg_t5, width="stretch", hide_index=True)
            render_table_legend(
                st,
                [
                    ("ADP / Rank / vs ADP", "Preseason ADP vs actual rank now (+ vs ADP = beating ADP)"),
                    ("Pick / Rd.Pk", "Overall draft pick # and Round.Pick slot (e.g. 2.4)"),
                    ("Avail % / Hlth/wk", "% of weeks played and Lock-In average when healthy"),
                    ("Surplus", "Value above expected isotonic pick curve for the selected Evaluation Lens"),
                    ("Verdict", "Diagnoses Elite Steal / Solid Hit vs Injured Talent / Talent Bust"),
                ],
                color_key="Emerald/Rose = positive vs negative surplus & ADP deltas; Blue → Emerald = better ADP/Rank/Pick & higher Healthy/wk; Verdict tinted semantically.",
            )

            col_u, col_r = st.columns([1.4, 1.0])
            with col_u:
                st.markdown('<div class="section-h">Top Undrafted Waiver Gems</div>', unsafe_allow_html=True)
                if len(undrafted_df) > 0:
                    u_src = undrafted_df.head(20)
                    u_disp = pd.DataFrame(
                        {
                            "Player": [f"{r.player_name} ({r.team})" for r in u_src.itertuples(index=False)],
                            "Owner": u_src["current_owner"],
                            "GP": u_src["games_played"],
                            "Avg": u_src["avg_fpts"],
                            "Wk Lock": u_src["weekly_lockin_avg"],
                            "Tot Lock": u_src["total_lockin_fpts"],
                            "WAR": u_src["lockin_war"],
                            "Rank": u_src["actual_rank_lockin"],
                            "ADP": u_src["adp_std"],
                        }
                    )
                    u_styled = apply_table_gradients(
                        u_disp,
                        seq_cols=["Tot Lock", "WAR", "Wk Lock", "Avg", "GP"],
                        reverse_cols=["Rank", "ADP"],
                    )
                    st.dataframe(
                        u_styled,
                        column_config={
                            "Player": st.column_config.TextColumn("Player", pinned=True, help="Undrafted breakout player and NBA team"),
                            "Owner": st.column_config.TextColumn("Owner", width="small", help="Current roster owner (or Waivers)"),
                            "GP": st.column_config.NumberColumn("GP", format="%d", width="small", help="Games played"),
                            "Avg": st.column_config.NumberColumn("Avg", format="%.1f", width="small", help="Per-game FPTS average"),
                            "Wk Lock": st.column_config.NumberColumn("Wk Lock", format="%.1f", width="small", help="Weekly best-game Lock-In average"),
                            "Tot Lock": st.column_config.NumberColumn("Tot Lock", format="%.1f", width="small", help="Cumulative Lock-In FPTS across played weeks"),
                            "WAR": st.column_config.NumberColumn("WAR", format="%.1f", width="small", help="Cumulative Lock-In points generated above waiver replacement R"),
                            "Rank": st.column_config.NumberColumn("Rank", format="%.0f", width="small", help="Overall raw Lock-In rank"),
                            "ADP": st.column_config.NumberColumn("ADP", format="%.1f", width="small", help="Preseason ADP (if listed)"),
                        },
                        width="stretch",
                        hide_index=True,
                    )
                    render_table_legend(
                        st,
                        [
                            ("Wk Lock / Tot Lock", "Weekly best-game average and season Lock-In total"),
                            ("WAR", "Total points generated above waiver replacement baseline R"),
                            ("Rank / ADP", "Overall raw Lock-In rank vs preseason ADP"),
                        ],
                        color_key="Blue → Emerald = higher WAR, Tot Lock, Wk Lock, Avg & better Rank.",
                    )
                else:
                    st.info("No undrafted breakouts found.")
            with col_r:
                st.markdown('<div class="section-h">Round-by-Round Value</div>', unsafe_allow_html=True)
                if len(round_df) > 0:
                    r_disp = pd.DataFrame(
                        {
                            "Rd": round_df["round"],
                            "Picks": round_df["picks"],
                            "Avail %": round_df["avg_availability_pct"],
                            "Hlth/wk": round_df["avg_healthy_weekly"],
                            "Eff Tot": round_df["avg_effective_total"],
                            "Exp Tot": round_df["expected_effective_total"],
                            "Hit %": round_df["hit_rate_pct"],
                        }
                    )
                    r_styled = apply_table_gradients(
                        r_disp,
                        seq_cols=["Avail %", "Hlth/wk", "Eff Tot", "Exp Tot", "Hit %"],
                    )
                    st.dataframe(
                        r_styled,
                        column_config={
                            "Rd": st.column_config.NumberColumn("Rd", format="%d", width="small", help="Draft round"),
                            "Picks": st.column_config.NumberColumn("Picks", format="%d", width="small", help="Number of picks in round"),
                            "Avail %": st.column_config.NumberColumn("Avail %", format="%.1f%%", width="small", help="Average availability % in round"),
                            "Hlth/wk": st.column_config.NumberColumn("Hlth/wk", format="%.2f", width="small", help="Mean healthy weekly Lock-In average"),
                            "Eff Tot": st.column_config.NumberColumn("Eff Tot", format="%.1f", width="small", help="Actual replacement-adjusted total FPTS"),
                            "Exp Tot": st.column_config.NumberColumn("Exp Tot", format="%.1f", width="small", help="Expected round total from pick curve"),
                            "Hit %": st.column_config.NumberColumn("Hit %", format="%.1f%%", width="small", help="% of picks in round beating pick-curve expectations"),
                        },
                        width="stretch",
                        hide_index=True,
                    )
                    render_table_legend(
                        st,
                        [
                            ("Eff Tot vs Exp Tot", "Actual replacement-adjusted points vs round pick-curve baseline"),
                            ("Hit %", "Share of picks in that round returning >=0 WAR surplus"),
                        ],
                        color_key="Blue → Emerald = higher round Hit %, Avail %, Hlth/wk & Eff Tot.",
                    )

    # ------------------------------------------------------------------ TAB 6
    with tab6:
        st.markdown('<div class="section-h">v6 Model Audit & Walk-Forward Out-of-Sample Backtest</div>', unsafe_allow_html=True)
        if st.button("🔄 Run / Refresh Walk-Forward Backtest"):
            with st.spinner("Running chronological walk-forward backtest..."):
                run_walk_forward_backtest(raw_df, scoring=snapshot.scoring_settings, report_path=cfg.backtest_report_path)

        if cfg.backtest_report_path.exists():
            rep = json.loads(cfg.backtest_report_path.read_text(encoding="utf-8"))
            m = rep["metrics"]
            pol = rep["lockin_policy"]
            bc1, bc2, bc3, bc4, bc5 = st.columns(5)
            mae_key = "v6_mae" if "v6_mae" in m else "v5_mae"
            dp_key = "v6_dp_fpts" if "v6_dp_fpts" in pol else "v5_dp_fpts"
            bc1.metric("Model MAE vs Avg", f"{m[mae_key]:.3f}", f"{m[mae_key] - m['season_avg_mae']:+.3f}")
            bc2.metric("Minutes MAE", f"{m.get('minutes_mae', 0.0):.2f} min")
            bc3.metric("68% Conformal Cov", f"{m['overall_68_coverage_pct']:.1f}%")
            bc4.metric("DP Policy FPTS/slot", f"{pol[dp_key]:.2f}", f"+{pol['edge_vs_naive']:.2f} vs Naive")
            bc5.metric("Edge vs Passive", f"+{pol['edge_vs_passive']:.2f}", f"{pol['diff_win_rate_pct']:.1f}% H2H win when diff")

            t_col, f_col = st.columns(2)
            with t_col:
                st.markdown("**Tier Calibration Audit**")
                tc_raw = pd.DataFrame(rep["tier_calibration"])
                mae_col = "v6_mae" if "v6_mae" in tc_raw.columns else ("v5_mae" if "v5_mae" in tc_raw.columns else tc_raw.columns[3])
                tc_disp = pd.DataFrame(
                    {
                        "Tier": tc_raw["tier"],
                        "Games": tc_raw["n"],
                        "Avg MAE": tc_raw["season_avg_mae"],
                        "v6 MAE": tc_raw[mae_col],
                        "Bias": tc_raw["bias"],
                        "68% Cov": tc_raw["coverage_68_pct"],
                    }
                )
                tc_styled = apply_table_gradients(
                    tc_disp,
                    diverging_cols=["Bias"],
                    seq_cols=["68% Cov"],
                    reverse_cols=["v6 MAE", "Avg MAE"],
                )
                st.dataframe(
                    tc_styled,
                    column_config={
                        "Tier": st.column_config.TextColumn("Tier", pinned=True, help="Player scoring tier bucket"),
                        "Games": st.column_config.NumberColumn("Games", format="%d", width="small", help="Out-of-sample evaluation games in tier"),
                        "Avg MAE": st.column_config.NumberColumn("Avg MAE", format="%.3f", width="small", help="Baseline Season Average Mean Absolute Error"),
                        "v6 MAE": st.column_config.NumberColumn("v6 MAE", format="%.3f", width="small", help="v6 model Mean Absolute Error (lower is better)"),
                        "Bias": st.column_config.NumberColumn("Bias", format="%+.3f", width="small", help="Mean prediction error (pred minus actual; closer to 0 is better)"),
                        "68% Cov": st.column_config.NumberColumn("68% Cov", format="%.1f%%", width="small", help="% of actual games falling inside conformal 16%–84% interval (target ~68%)"),
                    },
                    width="stretch",
                    hide_index=True,
                )
                render_table_legend(
                    st,
                    [
                        ("Avg MAE vs v6 MAE", "Mean Absolute Error vs naive Season Avg baseline (lower = more accurate)"),
                        ("Bias", "Average signed error (Pred - Actual); near 0.000 = well-calibrated"),
                        ("68% Cov", "Empirical coverage of conformal 16th–84th% interval (~68% ideal)"),
                    ],
                    color_key="Blue → Emerald = lower v6 MAE / Avg MAE and higher 68% Cov; Emerald/Rose = positive vs negative Bias.",
                )
            with f_col:
                imp_df = pd.DataFrame(rep["feature_importance"]).sort_values("ridge_abs_beta", ascending=True)
                fig_imp = px.bar(
                    imp_df,
                    x="ridge_abs_beta",
                    y="feature",
                    orientation="h",
                    title="Top Features (Standardized Ridge |Beta|)",
                    height=340,
                )
                fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,0.5)")
                st.plotly_chart(fig_imp, width="stretch")
        else:
            st.info("Click above or run `python -m sleeper_lockin backtest` to generate the report.")


if __name__ == "__main__":
    main()
