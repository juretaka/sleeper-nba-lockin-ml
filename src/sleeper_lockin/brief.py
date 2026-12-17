"""Daily Gemini-ready brief (MD + JSON) and mobile-first GitHub Pages HTML generator."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sleeper_lockin.data.sleeper import LeagueSnapshot
from sleeper_lockin.engine.lockin_dp import _canonical_eval_draws, _compute_matchup_odds


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val * 100:.1f}%"


def _fmt_delta(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val * 100:+.1f}%"


def generate_daily_outputs(
    snapshot: LeagueSnapshot,
    matchup: dict[str, Any],
    waiver_df: pd.DataFrame,
    rankings_df: pd.DataFrame,
    reports_dir: Path,
    docs_dir: Path,
    draft_analysis: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write reports/daily_brief.md, reports/daily_brief.json, and docs/brief.html."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    my_res = matchup["my"]
    opp_res = matchup.get("opp")
    my_team = my_res["team"]
    opp_team = opp_res["team"] if opp_res else None
    win_prob = matchup.get("win_prob")
    margin = matchup.get("margin_mean")
    decisions: list[dict] = matchup.get("decisions", [])

    win_prob_low: float | None = matchup.get("win_prob_low")
    win_prob_high: float | None = matchup.get("win_prob_high")
    margin_sd: float | None = matchup.get("margin_sd")
    if opp_res and opp_team and win_prob is not None and (win_prob_low is None or win_prob_high is None or margin_sd is None):
        odds = _compute_matchup_odds(_canonical_eval_draws(my_res), _canonical_eval_draws(opp_res))
        win_prob_low = odds["win_prob_low"]
        win_prob_high = odds["win_prob_high"]
        margin_sd = round(float(odds["margin_sd"]), 1)

    # 1. JSON payload
    payload = {
        "generated_at_utc": now_utc,
        "league_id": snapshot.league_id,
        "league_name": snapshot.league_name,
        "season": snapshot.season,
        "week": snapshot.week,
        "team": {
            "name": my_team.display_name,
            "record": f"{my_team.wins}-{my_team.losses}",
            "proj_mean": round(my_res["mean"], 1),
            "proj_sd": round(my_res["sd"], 1),
            "p10": round(my_res["p10"], 1),
            "p90": round(my_res["p90"], 1),
        },
        "opponent": (
            {
                "name": opp_team.display_name,
                "record": f"{opp_team.wins}-{opp_team.losses}",
                "proj_mean": round(opp_res["mean"], 1),
                "proj_sd": round(opp_res["sd"], 1),
                "p10": round(opp_res["p10"], 1),
                "p90": round(opp_res["p90"], 1),
            }
            if opp_team and opp_res
            else None
        ),
        "win_prob": round(win_prob, 4) if win_prob is not None else None,
        "win_prob_low": win_prob_low,
        "win_prob_high": win_prob_high,
        "margin_mean": round(margin, 1) if margin is not None else None,
        "margin_sd": margin_sd,
        "decisions": decisions,
        "top_waivers": waiver_df.head(10).to_dict(orient="records") if len(waiver_df) else [],
        "power_rankings": rankings_df.to_dict(orient="records") if len(rankings_df) else [],
        "draft_summary": draft_analysis.get("summary") if draft_analysis else None,
        "draft_grades": (
            draft_analysis["team_grades_df"].to_dict(orient="records")
            if draft_analysis and len(draft_analysis.get("team_grades_df", []))
            else []
        ),
    }
    json_path = reports_dir / "daily_brief.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    # 2. Gemini-ready Markdown Brief
    lines: list[str] = [
        f"# Sleeper Lock-In Daily Brief — Week {snapshot.week}",
        f"*Updated {now_utc} | League: {snapshot.league_name} (`{snapshot.league_id}`)*",
        "",
        "## Matchup Outlook",
    ]
    if opp_team and opp_res and win_prob is not None:
        range_md = (
            f" (Range: **{win_prob_low * 100:.0f}%–{win_prob_high * 100:.0f}%**, "
            f"Margin: **{margin:+.1f} ± {margin_sd:.1f}**)"
            if (win_prob_low is not None and win_prob_high is not None and margin_sd is not None)
            else f" (Projected Margin: **{margin:+.1f}**)"
        )
        lines.extend(
            [
                f"- **{my_team.display_name}** ({my_team.wins}-{my_team.losses}): **{my_res['mean']:.1f}** +/- {my_res['sd']:.1f} (10th-90th: {my_res['p10']:.1f}-{my_res['p90']:.1f})",
                f"- **{opp_team.display_name}** ({opp_team.wins}-{opp_team.losses}): **{opp_res['mean']:.1f}** +/- {opp_res['sd']:.1f} (10th-90th: {opp_res['p10']:.1f}-{opp_res['p90']:.1f})",
                f"- **Win Probability:** **{win_prob * 100:.1f}%**{range_md}",
            ]
        )
    else:
        lines.append(
            f"- **{my_team.display_name}**: **{my_res['mean']:.1f}** +/- {my_res['sd']:.1f} (No opponent paired)"
        )

    lines.extend(["", "## Lock-In Decisions (EV vs Win%-Optimal)"])
    if decisions:
        lines.append("| Slot | Player | Status | Current | Next Game | Next Pred | EV Cut | Win% Cut | Rec (Win% Delta) |")
        lines.append("|---|---|---|---|---|---:|---:|---:|---|")
        for d in decisions:
            cur_s = f"{d['current_score']:.1f}" if d["current_score"] is not None else "-"
            win_cut = f"{d['win_opt_cutoff']:.1f}" if d["win_opt_cutoff"] is not None else "-"
            rec_s = d["recommendation"]
            if d["win_prob_delta"] is not None:
                rec_s = f"**{rec_s}** ({_fmt_delta(d['win_prob_delta'])})"
            lines.append(
                f"| {d['slot']} | {d['player_name']} ({d['team']}) | {d['status']} | {cur_s} | {d['next_game']} | {d['next_pred']:.1f} | {d['ev_cutoff']:.1f} | {win_cut} | {rec_s} |"
            )
    else:
        lines.append("No open Lock-In decisions remaining this week.")

    lines.extend(["", "## Top Waiver & Streaming Targets"])
    if len(waiver_df) > 0:
        lines.append("| Player | Pos | Rem G | Rem EV | Next Wk EV | Win% Gain | Context |")
        lines.append("|---|---|---:|---:|---:|---:|---|")
        for r in waiver_df.head(8).itertuples(index=False):
            wg = _fmt_delta(r.win_pct_gain) if pd.notna(r.win_pct_gain) else "-"
            lines.append(
                f"| {r.player_name} ({r.team}) | {r.positions} | {r.rem_games} | {r.rem_week_ev:.1f} | {r.next_week_ev:.1f} | {wg} | {r.tags} |"
            )
    else:
        lines.append("No active waiver targets with remaining games found.")

    lines.extend(["", "## League Power Rankings & Playoff Odds"])
    if len(rankings_df) > 0:
        lines.append("| # | Team | Rec | Weekly EV | Proj W | Playoff% | Bye% | Champ% |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|")
        for r in rankings_df.itertuples(index=False):
            lines.append(
                f"| {r.power_rank} | {r.team} | {r.record} | {r.true_weekly_ev:.1f} | {r.proj_wins:.1f} | {r.playoff_pct:.1f}% | {r.bye_pct:.1f}% | {r.champ_pct:.1f}% |"
            )

    if draft_analysis and len(draft_analysis.get("team_grades_df", [])) > 0:
        tg = draft_analysis["team_grades_df"]
        my_grade_row = tg[tg["manager"] == my_team.display_name]
        lines.extend(["", "## Draft & ADP Value Snapshot"])
        if len(my_grade_row) > 0:
            mg = my_grade_row.iloc[0]
            lines.append(
                f"- **{my_team.display_name} Draft Grade:** **{mg['grade']}** (Healthy Talent Grade: **{mg.get('healthy_grade', mg['grade'])}**) "
                f"| Combined Surplus: **{mg['combined_surplus_fpts']:+.1f}** | Avg Avail: {mg['avg_availability_pct']:.1f}% | Injury Drag: {mg['total_injury_drag_fpts']:+.1f}"
            )
            lines.append(f"- **Best Pick:** {mg['best_steal']} | **Biggest Miss:** {mg['biggest_bust']}")
        top_steals = draft_analysis["summary"].get("top_steals", [])[:3]
        if top_steals:
            steal_str = ", ".join(
                f"{s['player_name']} (#{int(s['pick_no'])}, {s['surplus_total_fpts']:+.1f})"
                for s in top_steals
            )
            lines.append(f"- **League Steals:** {steal_str}")
        top_busts = draft_analysis["summary"].get("biggest_busts", [])[:3]
        if top_busts:
            bust_str = ", ".join(
                f"{b['player_name']} (#{int(b['pick_no'])}, {b['surplus_total_fpts']:+.1f})"
                for b in top_busts
            )
            lines.append(f"- **League Busts:** {bust_str}")

    lines.extend(
        [
            "",
            "---",
            "*Tip for Gemini mobile: paste this brief and ask follow-ups like 'Should I lock X or stream Y?'*",
        ]
    )
    md_path = reports_dir / "daily_brief.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    # 3. Mobile-first Static HTML (docs/index.html for GitHub Pages)
    win_pct_str = f"{win_prob * 100:.1f}%" if win_prob is not None else "N/A"
    win_color = "#22c55e" if (win_prob or 0) >= 0.55 else ("#eab308" if (win_prob or 0) >= 0.45 else "#ef4444")

    decision_cards = []
    for d in decisions:
        rec = d["recommendation"]
        badge_cls = "badge-lock" if rec == "LOCK" else ("badge-pass" if rec == "PASS" else "badge-up")
        cur_txt = f"Cur: <b>{d['current_score']:.1f}</b>" if d["current_score"] is not None else "Upcoming"
        delta_txt = _fmt_delta(d["win_prob_delta"]) if d["win_prob_delta"] is not None else ""
        win_cut_txt = f"{d['win_opt_cutoff']:.1f}" if d["win_opt_cutoff"] is not None else "-"
        decision_cards.append(
            f"""
            <div class="card-row">
              <div class="row-top">
                <div><span class="slot-pill">{html.escape(d['slot'])}</span> <b>{html.escape(d['player_name'])}</b> <span class="muted">({html.escape(d['team'])})</span></div>
                <span class="badge {badge_cls}">{html.escape(rec)} {html.escape(delta_txt)}</span>
              </div>
              <div class="row-meta">
                <span>{cur_txt}</span>
                <span>Next: {html.escape(d['next_game'])} (<b>{d['next_pred']:.1f}</b>)</span>
                <span>EV Cut: <b>{d['ev_cutoff']:.1f}</b></span>
                <span>Win% Cut: <b>{win_cut_txt}</b></span>
              </div>
            </div>"""
        )

    waiver_rows_html = []
    if len(waiver_df) > 0:
        for r in waiver_df.head(8).itertuples(index=False):
            wg = _fmt_delta(r.win_pct_gain) if pd.notna(r.win_pct_gain) else "-"
            waiver_rows_html.append(
                f"<tr><td><b>{html.escape(str(r.player_name))}</b> <span class='muted'>({html.escape(str(r.team))})</span><br><small class='muted'>{html.escape(str(r.tags))}</small></td>"
                f"<td>{r.rem_games}</td><td><b>{r.rem_week_ev:.1f}</b></td><td>{wg}</td></tr>"
            )

    rank_rows_html = []
    if len(rankings_df) > 0:
        for r in rankings_df.itertuples(index=False):
            hi = " class='me-row'" if r.team == my_team.display_name else ""
            rank_rows_html.append(
                f"<tr{hi}><td>{r.power_rank}</td><td><b>{html.escape(str(r.team))}</b> <small class='muted'>{r.record}</small></td>"
                f"<td>{r.true_weekly_ev:.1f}</td><td>{r.playoff_pct:.0f}%</td><td>{r.champ_pct:.1f}%</td></tr>"
            )

    opp_block = (
        f"<div class='vs-box'><div><div class='muted'>Opponent ({html.escape(opp_team.display_name)})</div><div class='big-num'>{opp_res['mean']:.1f}</div><div class='muted'>SD {opp_res['sd']:.1f}</div></div></div>"
        if opp_team and opp_res
        else ""
    )

    draft_card_html = ""
    if draft_analysis and len(draft_analysis.get("team_grades_df", [])) > 0:
        tg = draft_analysis["team_grades_df"]
        d_rows = []
        for r in tg.itertuples(index=False):
            hi = " class='me-row'" if r.manager == my_team.display_name else ""
            d_rows.append(
                f"<tr{hi}><td>{r.draft_rank}</td><td><b>{html.escape(str(r.manager))}</b></td>"
                f"<td><b>{html.escape(str(r.grade))}</b> <small class='muted'>({html.escape(str(getattr(r, 'healthy_grade', r.grade)))})</small></td>"
                f"<td>{r.combined_surplus_fpts:+.1f}</td><td>{r.avg_availability_pct:.0f}%</td></tr>"
            )
        draft_card_html = f"""
  <h2>Draft &amp; ADP Grades (Combined / Healthy)</h2>
  <div class="card">
    <table>
      <thead><tr><th>#</th><th>Manager</th><th>Grade</th><th>WAR Surplus</th><th>Avail%</th></tr></thead>
      <tbody>{"".join(d_rows)}</tbody>
    </table>
  </div>"""

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sleeper Lock-In Brief — Week {snapshot.week}</title>
<style>
  :root {{ --bg:#0b1220; --card:#131c2e; --border:#23314d; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:16px; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; line-height:1.45; }}
  .wrap {{ max-width:760px; margin:0 auto; }}
  h1 {{ font-size:1.35rem; margin:0 0 4px; }}
  h2 {{ font-size:1.05rem; margin:20px 0 10px; color:var(--accent); }}
  .muted {{ color:var(--muted); font-size:0.85rem; }}
  .hero {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px; margin-top:12px; }}
  .hero-card, .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; }}
  .big-num {{ font-size:1.6rem; font-weight:700; margin:2px 0; }}
  .card-row {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; margin-bottom:8px; }}
  .row-top {{ display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }}
  .row-meta {{ display:flex; flex-wrap:wrap; gap:12px; margin-top:6px; font-size:0.86rem; color:#cbd5e1; }}
  .slot-pill {{ background:#1e293b; border:1px solid #334155; padding:2px 7px; border-radius:6px; font-size:0.75rem; font-weight:600; }}
  .badge {{ padding:3px 9px; border-radius:999px; font-size:0.76rem; font-weight:700; }}
  .badge-lock {{ background:#14532d; color:#86efac; }}
  .badge-pass {{ background:#7c2d12; color:#fdba74; }}
  .badge-up {{ background:#1e3a8a; color:#93c5fd; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.88rem; }}
  th, td {{ text-align:left; padding:8px 6px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:600; font-size:0.78rem; text-transform:uppercase; }}
  .me-row {{ background:rgba(56,189,248,0.10); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>🏀 {html.escape(snapshot.league_name)} — Week {snapshot.week}</h1>
  <div class="muted">Updated {now_utc} • {html.escape(my_team.display_name)} ({my_team.wins}-{my_team.losses})</div>

  <div class="hero">
    <div class="hero-card">
      <div class="muted">Win Probability</div>
      <div class="big-num" style="color:{win_color};">{win_pct_str}</div>
      <div class="muted">{f"Range: {win_prob_low*100:.0f}%–{win_prob_high*100:.0f}% • " if win_prob_low is not None and win_prob_high is not None else ""}Margin: {f"{margin:+.1f}" if margin is not None else "-"}</div>
    </div>
    <div class="hero-card">
      <div class="muted">{html.escape(my_team.display_name)} Proj</div>
      <div class="big-num">{my_res['mean']:.1f}</div>
      <div class="muted">10th–90th: {my_res['p10']:.0f}–{my_res['p90']:.0f}</div>
    </div>
    {f'<div class="hero-card">{opp_block}</div>' if opp_block else ''}
  </div>

  <h2>Lock-In Decisions (EV vs Win%-Optimal)</h2>
  {"".join(decision_cards) if decision_cards else '<div class="card muted">No open Lock-In decisions remaining this week.</div>'}

  <h2>Top Waiver &amp; Streaming Targets</h2>
  <div class="card">
    <table>
      <thead><tr><th>Player</th><th>G</th><th>Rem EV</th><th>Win% Δ</th></tr></thead>
      <tbody>{"".join(waiver_rows_html) if waiver_rows_html else "<tr><td colspan='4' class='muted'>No targets found.</td></tr>"}</tbody>
    </table>
  </div>

  <h2>Power Rankings &amp; Playoff Odds</h2>
  <div class="card">
    <table>
      <thead><tr><th>#</th><th>Team</th><th>Wk EV</th><th>PO%</th><th>Champ%</th></tr></thead>
      <tbody>{"".join(rank_rows_html) if rank_rows_html else "<tr><td colspan='5' class='muted'>No rankings available.</td></tr>"}</tbody>
    </table>
  </div>{draft_card_html}
</div>
</body>
</html>"""

    html_path = docs_dir / "brief.html"
    html_path.write_text(html_doc, encoding="utf-8")

    return {"json": json_path, "md": md_path, "html": html_path}
