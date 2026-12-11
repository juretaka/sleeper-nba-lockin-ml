/* Charts & SVG Gauge Helpers for Sleeper Lock-In Pro */
(function (global) {
  "use strict";

  const PLOTLY_CFG = { responsive: true, displayModeBar: false };

  function makeLayout(overrides) {
    const ov = overrides || {};
    return {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(11, 17, 32, 0.48)",
      font: { family: "Inter, system-ui, sans-serif", color: "#CBD5E1", size: 12 },
      margin: { t: 48, b: 40, l: 52, r: 18, ...(ov.margin || {}) },
      ...ov,
      xaxis: {
        gridcolor: "rgba(148, 163, 184, 0.09)",
        zerolinecolor: "rgba(148, 163, 184, 0.16)",
        automargin: true,
        ...(ov.xaxis || {}),
      },
      yaxis: {
        gridcolor: "rgba(148, 163, 184, 0.09)",
        zerolinecolor: "rgba(148, 163, 184, 0.16)",
        automargin: true,
        ...(ov.yaxis || {}),
      },
    };
  }

  function renderWinGauge(container, winProb) {
    const el = typeof container === "string" ? document.querySelector(container) : container;
    if (!el) return;
    if (winProb === null || winProb === undefined) {
      el.innerHTML = `<div class="kpi-lbl">Matchup Win Odds</div><div class="kpi-val kpi-cyan">BYE WEEK</div><div class="kpi-sub">No opponent this week</div>`;
      return;
    }
    const pct = Math.max(0, Math.min(100, Number(winProb) * 100));
    const color = pct >= 58 ? "#10B981" : (pct >= 42 ? "#F59E0B" : "#F43F5E");
    const glow = pct >= 58 ? "rgba(16,185,129,0.28)" : (pct >= 42 ? "rgba(245,158,11,0.28)" : "rgba(244,63,94,0.28)");
    const r = 68;
    const cx = 100, cy = 100;
    const circ = Math.PI * r;
    const dashOffset = circ * (1 - pct / 100);

    el.innerHTML = `
      <div style="text-align:center;width:100%;">
        <div class="kpi-lbl" style="margin-bottom:4px;">Matchup Win Odds</div>
        <svg viewBox="0 0 200 122" style="width:100%;max-width:225px;overflow:visible;">
          <defs>
            <filter id="gaugeGlow" x="-20%" y="-20%" width="140%" height="140%">
              <feDropShadow dx="0" dy="0" stdDeviation="4" flood-color="${glow}" />
            </filter>
          </defs>
          <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}"
                fill="none" stroke="rgba(148,163,184,0.16)" stroke-width="13" stroke-linecap="round" />
          <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}"
                fill="none" stroke="${color}" stroke-width="13" stroke-linecap="round"
                stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${dashOffset.toFixed(1)}"
                filter="url(#gaugeGlow)" />
          <text x="${cx}" y="${cy - 8}" text-anchor="middle" fill="#F8FAFC"
                font-family="Plus Jakarta Sans, sans-serif" font-weight="800" font-size="30">${pct.toFixed(1)}%</text>
          <text x="26" y="${cy + 16}" text-anchor="middle" fill="#64748B" font-size="10" font-family="JetBrains Mono, monospace">0%</text>
          <text x="100" y="13" text-anchor="middle" fill="#64748B" font-size="10" font-family="JetBrains Mono, monospace">50%</text>
          <text x="174" y="${cy + 16}" text-anchor="middle" fill="#64748B" font-size="10" font-family="JetBrains Mono, monospace">100%</text>
        </svg>
      </div>`;
  }

  function plotMatchupDist(elId, matchup) {
    if (!global.Plotly || !matchup.opp) return;
    const traces = [
      {
        x: matchup.my.draws,
        type: "histogram",
        name: matchup.my.display_name,
        opacity: 0.68,
        marker: { color: "#38BDF8" },
        nbinsx: 45,
      },
      {
        x: matchup.opp.draws,
        type: "histogram",
        name: matchup.opp.display_name,
        opacity: 0.52,
        marker: { color: "#F97316" },
        nbinsx: 45,
      },
    ];
    const layout = makeLayout({
      barmode: "overlay",
      title: { text: "Simulated Weekly Score Distributions (40k Trials)", font: { size: 14, color: "#F1F5F9" }, x: 0.02 },
      xaxis: { type: "linear", title: "Final Weekly FPTS" },
      yaxis: { type: "linear", title: "Simulations" },
      height: 305,
      margin: { t: 54, b: 42, l: 54, r: 18 },
      legend: { orientation: "h", y: 1.03, yanchor: "bottom", x: 1, xanchor: "right" },
      shapes: [
        { type: "line", x0: matchup.my.mean, x1: matchup.my.mean, y0: 0, y1: 1, yref: "paper", line: { color: "#38BDF8", width: 2, dash: "dash" } },
        { type: "line", x0: matchup.opp.mean, x1: matchup.opp.mean, y0: 0, y1: 1, yref: "paper", line: { color: "#F97316", width: 2, dash: "dash" } },
      ],
    });
    global.Plotly.newPlot(elId, traces, layout, PLOTLY_CFG);
  }

  function plotPosComparison(elId, teamName, posRows) {
    if (!global.Plotly || !posRows || !posRows.length) return;
    const groups = posRows.map((r) => r.group);
    const traces = [
      { y: groups, x: posRows.map((r) => Number(r.team_ev) || 0), name: teamName || "Your Team", type: "bar", orientation: "h", marker: { color: "#38BDF8" } },
      { y: groups, x: posRows.map((r) => Number(r.league_avg_ev) || 0), name: "League Avg", type: "bar", orientation: "h", marker: { color: "#475569" } },
    ];
    global.Plotly.newPlot(elId, traces, makeLayout({
      barmode: "group",
      title: { text: "Positional Strength vs. League Average (Weekly EV)", font: { size: 14, color: "#F1F5F9" }, x: 0.02 },
      xaxis: { type: "linear", title: "Weekly EV" },
      yaxis: { type: "category", automargin: true },
      height: 275,
      margin: { t: 52, b: 36, l: 16, r: 16 },
      legend: { orientation: "h", y: 1.03, yanchor: "bottom", x: 1, xanchor: "right" },
    }), PLOTLY_CFG);
  }

  function plotPowerOdds(elId, rows) {
    if (!global.Plotly || !rows || !rows.length) return;
    const teams = rows.map((r) => r.team);
    const traces = [
      { x: teams, y: rows.map((r) => Number(r.playoff_pct) || 0), name: "Playoff %", type: "bar", marker: { color: "#38BDF8" } },
      { x: teams, y: rows.map((r) => Number(r.bye_pct) || 0), name: "Top-2 Bye %", type: "bar", marker: { color: "#A78BFA" } },
      { x: teams, y: rows.map((r) => Number(r.champ_pct) || 0), name: "Championship %", type: "bar", marker: { color: "#10B981" } },
    ];
    global.Plotly.newPlot(elId, traces, makeLayout({
      barmode: "group",
      title: { text: "Playoff, First-Round Bye & Championship Probabilities", font: { size: 14, color: "#F1F5F9" }, x: 0.02 },
      xaxis: { type: "category", automargin: true },
      yaxis: { type: "linear", title: "Probability %", range: [0, 105] },
      height: 330,
      margin: { t: 56, b: 56, l: 54, r: 18 },
      legend: { orientation: "h", y: 1.03, yanchor: "bottom", x: 1, xanchor: "right" },
    }), PLOTLY_CFG);
  }

  function plotHistoryTrajectory(elId, weeklyRows, metricKey, myTeamName) {
    if (!global.Plotly || !weeklyRows || !weeklyRows.length) return;
    if (metricKey === "oracle_vs_actual") {
      const sel = weeklyRows.filter((r) => r.manager === myTeamName && r.oracle_max_pts !== null && r.oracle_max_pts !== undefined);
      if (!sel.length) {
        document.getElementById(elId).innerHTML = `<div class="muted" style="padding:32px;text-align:center;">Boxscore Oracle logs are available for 2025–26 &amp; 2026–27 seasons.</div>`;
        return;
      }
      const x = sel.map((r) => r.period_label);
      const traces = [];
      if (sel.some((r) => r.roster_oracle_max_pts !== null && r.roster_oracle_max_pts !== undefined)) {
        traces.push({
          x,
          y: sel.map((r) => Number(r.roster_oracle_max_pts ?? r.oracle_max_pts)),
          name: "Full-Roster Legal Max (Incl. Bench)",
          mode: "lines+markers",
          line: { color: "#A78BFA", width: 2.2, dash: "dot" },
        });
      }
      traces.push(
        { x, y: sel.map((r) => Number(r.oracle_max_pts)), name: "Starter Oracle Max", mode: "lines+markers", line: { color: "#38BDF8", width: 2.5, dash: "dash" } },
        { x, y: sel.map((r) => Number(r.points)), name: "Actual Lock-In Score", mode: "lines+markers", fill: "tonexty", fillcolor: "rgba(56,189,248,0.12)", line: { color: "#10B981", width: 3.2 } },
        { x, y: sel.map((r) => Number(r.passive_pts)), name: "Passive Final-Game Baseline", mode: "lines+markers", line: { color: "#94A3B8", width: 2, dash: "dot" } }
      );
      global.Plotly.newPlot(elId, traces, makeLayout({
        title: { text: `${myTeamName}: Actual vs Starter Max, Full-Roster Slot Max & Passive`, font: { size: 14, color: "#F1F5F9" }, x: 0.02 },
        xaxis: { type: "category", automargin: true },
        yaxis: { type: "linear", title: "Weekly FPTS" },
        height: 360,
        margin: { t: 58, b: 44, l: 56, r: 18 },
        legend: { orientation: "h", y: 1.03, yanchor: "bottom", x: 1, xanchor: "right" },
      }), PLOTLY_CFG);
      return;
    }

    const metaMap = {
      cum_allplay_pct: ["Cumulative All-Play Win%", "All-Play Win %", false],
      cum_power_rank: ["Historical Power Rank (1 = Best)", "All-Play Rank", true],
      cum_opt_allplay_pct: ["Optimal-Locking All-Play Win%", "Optimal All-Play Win %", false],
      cum_opt_power_rank: ["Optimal-Locking Power Rank (1 = Best)", "Optimal Rank", true],
      points: ["Weekly FPTS Scored", "Weekly FPTS", false],
      full_slot_equiv: ["Normalized FPTS (9-Slot Equiv)", "Normalized 9-Slot FPTS", false],
      rolling_3wk_fpts: ["3-Week Rolling Avg FPTS", "3-Wk Avg FPTS", false],
    };
    const [title, yTitle, revY] = metaMap[metricKey] || metaMap.cum_allplay_pct;
    const byMgr = new Map();
    weeklyRows.forEach((r) => {
      if (!byMgr.has(r.manager)) byMgr.set(r.manager, []);
      byMgr.get(r.manager).push(r);
    });
    const traces = [];
    byMgr.forEach((rows, mgr) => {
      const isMe = mgr === myTeamName;
      traces.push({
        x: rows.map((r) => r.period_label),
        y: rows.map((r) => r[metricKey] !== null && r[metricKey] !== undefined ? Number(r[metricKey]) : null),
        name: mgr,
        mode: rows.length <= 24 ? "lines+markers" : "lines",
        line: { width: isMe ? 3.8 : 1.8 },
        opacity: isMe ? 1.0 : 0.72,
      });
    });
    const yaxis = { type: "linear", title: yTitle };
    if (revY) yaxis.autorange = "reversed";
    global.Plotly.newPlot(elId, traces, makeLayout({
      title: { text: `Trajectory — ${title}`, font: { size: 14, color: "#F1F5F9" }, x: 0.02 },
      xaxis: { type: "category", automargin: true },
      yaxis,
      height: 390,
      margin: { t: 62, b: 64, l: 56, r: 18 },
      legend: { orientation: "h", y: -0.18, x: 0.5, xanchor: "center" },
    }), PLOTLY_CFG);
  }

  function plotHistoryQuadrant(elId, sumRows, mode) {
    if (!global.Plotly || !sumRows || !sumRows.length) return;
    let rows = sumRows, xKey, yKey, title, xTitle, yTitle;
    const hasLi = sumRows.some((r) => r.lockin_skill_pct !== null && r.lockin_skill_pct !== undefined);
    if (mode === "skill" && hasLi) {
      rows = sumRows.filter((r) => r.lockin_skill_pct !== null && r.avg_oracle_max !== null);
      xKey = "avg_oracle_max"; yKey = "lockin_skill_pct";
      title = "Lock-In Skill % vs Theoretical Roster Ceiling";
      xTitle = "Avg Theoretical Max (Roster Ceiling)";
      yTitle = "Lock-In Skill % Above Passive";
    } else {
      xKey = "std_fpts"; yKey = "norm_weekly_fpts";
      title = "Slot-Normalized Scoring vs Volatility (SD)";
      xTitle = "Weekly Std Dev";
      yTitle = "Normalized 9-Slot Weekly FPTS";
    }
    const xs = rows.map((r) => Number(r[xKey]));
    const ys = rows.map((r) => Number(r[yKey]));
    const meanX = xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
    const meanY = ys.reduce((a, b) => a + b, 0) / Math.max(1, ys.length);
    global.Plotly.newPlot(elId, [{
      x: xs,
      y: ys,
      text: rows.map((r) => r.manager),
      mode: "markers+text",
      textposition: "top center",
      marker: {
        size: 11,
        color: rows.map((r) => Number(r.allplay_win_pct)),
        colorscale: "Viridis",
        showscale: true,
        colorbar: { title: "AP%", thickness: 12 },
      },
    }], makeLayout({
      title: { text: title, font: { size: 13.5, color: "#F1F5F9" }, x: 0.02 },
      xaxis: { type: "linear", title: xTitle },
      yaxis: { type: "linear", title: yTitle },
      height: 360,
      shapes: [
        { type: "line", x0: meanX, x1: meanX, y0: 0, y1: 1, yref: "paper", line: { color: "#64748B", dash: "dash", width: 1 } },
        { type: "line", x0: 0, x1: 1, xref: "paper", y0: meanY, y1: meanY, line: { color: "#64748B", dash: "dash", width: 1 } },
      ],
    }), PLOTLY_CFG);
  }

  function plotHistoryLuck(elId, sumRows) {
    if (!global.Plotly || !sumRows || !sumRows.length) return;
    global.Plotly.newPlot(elId, [{
      x: sumRows.map((r) => Number(r.allplay_win_pct)),
      y: sumRows.map((r) => Number(r.h2h_win_pct)),
      text: sumRows.map((r) => r.manager),
      customdata: sumRows.map((r) => Number(r.schedule_luck_wins)),
      hovertemplate: "<b>%{text}</b><br>All-Play: %{x:.1f}%<br>H2H: %{y:.1f}%<br>Luck: %{customdata:+.2f} W<extra></extra>",
      mode: "markers+text",
      textposition: "top center",
      marker: {
        size: 11,
        color: sumRows.map((r) => Number(r.schedule_luck_wins)),
        colorscale: [[0, "#F43F5E"], [0.5, "#94A3B8"], [1, "#10B981"]],
        cmid: 0,
        showscale: true,
        colorbar: { title: "Luck W", thickness: 12 },
      },
    }], makeLayout({
      title: { text: "Schedule Luck: Actual H2H Win% vs All-Play Win%", font: { size: 13.5, color: "#F1F5F9" }, x: 0.02 },
      xaxis: { type: "linear", title: "Round-Robin All-Play Win %" },
      yaxis: { type: "linear", title: "Actual H2H Win %" },
      height: 360,
      shapes: [{ type: "line", x0: 0, y0: 0, x1: 100, y1: 100, line: { color: "#64748B", dash: "dash", width: 1 } }],
    }), PLOTLY_CFG);
  }

  function plotHistoryHeatmap(elId, matrix) {
    if (!global.Plotly || !matrix || !matrix.managers || !matrix.managers.length) return;
    const textVals = (matrix.values || []).map((row) =>
      row.map((v) => (v === null || v === undefined ? "—" : `${Number(v).toFixed(0)}%`))
    );
    global.Plotly.newPlot(elId, [{
      z: matrix.values,
      x: matrix.managers,
      y: matrix.managers,
      text: textVals,
      texttemplate: "%{text}",
      type: "heatmap",
      colorscale: [[0, "#991B1B"], [0.5, "#1E293B"], [1, "#059669"]],
      zmin: 0,
      zmax: 100,
      xgap: 2,
      ygap: 2,
      hovertemplate: "%{y} vs %{x}: %{text}<extra></extra>",
    }], makeLayout({
      title: { text: "Pairwise Round-Robin Win% (Row Manager vs Column Manager)", font: { size: 13.5, color: "#F1F5F9" }, x: 0.02 },
      xaxis: { type: "category", side: "bottom", automargin: true },
      yaxis: { type: "category", autorange: "reversed", automargin: true },
      height: 430,
      margin: { t: 48, b: 64, l: 20, r: 20 },
    }), PLOTLY_CFG);
  }

  function plotDraftQuadrant(elId, picks) {
    if (!global.Plotly || !picks || !picks.length) return;
    const rows = picks.filter((r) => r.healthy_surplus_wk !== null && r.healthy_surplus_wk !== undefined);
    const verdicts = [...new Set(rows.map((r) => r.verdict))];
    const palette = {
      "Elite Steal": "#10B981",
      "Solid Hit": "#38BDF8",
      "Fair / Hold": "#94A3B8",
      "Injured Talent": "#A78BFA",
      "Talent Miss": "#F43F5E",
      "Early Bust / IR": "#FB7185",
    };
    const traces = verdicts.map((v) => {
      const sub = rows.filter((r) => r.verdict === v);
      return {
        x: sub.map((r) => Number(r.availability_pct)),
        y: sub.map((r) => Number(r.healthy_surplus_wk)),
        text: sub.map((r) => `${r.player_name} (#${r.pick_no}) — ${r.drafted_by}`),
        name: v,
        mode: "markers",
        marker: { size: 9, color: palette[v] || "#38BDF8", opacity: 0.88 },
      };
    });
    global.Plotly.newPlot(elId, traces, makeLayout({
      title: { text: "Injury vs Talent Quadrant (Availability vs Healthy Surplus/wk)", font: { size: 13.5, color: "#F1F5F9" }, x: 0.02 },
      xaxis: { type: "linear", title: "Availability (% Weeks Played)" },
      yaxis: { type: "linear", title: "Healthy Surplus (FPTS/wk)" },
      height: 390,
      margin: { t: 48, b: 84, l: 56, r: 18 },
      legend: { orientation: "h", y: -0.24, x: 0.5, xanchor: "center" },
      shapes: [
        { type: "line", x0: 60, x1: 60, y0: 0, y1: 1, yref: "paper", line: { color: "#64748B", dash: "dash", width: 1 } },
        { type: "line", x0: 0, x1: 1, xref: "paper", y0: 0, y1: 0, line: { color: "#64748B", dash: "dash", width: 1 } },
      ],
    }), PLOTLY_CFG);
  }

  function plotDraftCurve(elId, picks, lensMode, xAxisMode) {
    if (!global.Plotly || !picks || !picks.length) return;
    const xCol = xAxisMode === "pick" ? "pick_no" : "adp_std";
    const xLbl = xAxisMode === "pick" ? "Draft Pick #" : "Sleeper ADP";
    let yCol = "effective_total_fpts", expCol = "expected_effective_total", cCol = "combined_surplus_fpts", yLbl = "Combined Effective FPTS";
    if (lensMode === "healthy") {
      yCol = "healthy_weekly_avg"; expCol = "expected_healthy_weekly"; cCol = "healthy_surplus_wk"; yLbl = "Healthy Weekly Lock-In Avg";
    } else if (lensMode === "raw") {
      yCol = "total_lockin_fpts"; expCol = "expected_total_lockin"; cCol = "raw_total_surplus_fpts"; yLbl = "Raw Total Lock-In FPTS";
    }
    const pts = picks.filter((r) => r[xCol] !== null && r[yCol] !== null);
    const traces = [{
      x: pts.map((r) => Number(r[xCol])),
      y: pts.map((r) => Number(r[yCol])),
      text: pts.map((r) => `${r.player_name} (${r.drafted_by})`),
      mode: "markers",
      name: "Picks",
      marker: {
        size: 8.5,
        color: pts.map((r) => Number(r[cCol]) || 0),
        colorscale: [[0, "#F43F5E"], [0.5, "#CBD5E1"], [1, "#10B981"]],
        cmid: 0,
        showscale: true,
        colorbar: { title: "Surplus", thickness: 12 },
      },
    }];
    if (xCol === "pick_no") {
      const sorted = [...picks].sort((a, b) => Number(a.pick_no) - Number(b.pick_no));
      traces.push({
        x: sorted.map((r) => Number(r.pick_no)),
        y: sorted.map((r) => Number(r[expCol])),
        mode: "lines",
        name: "Expected Curve",
        line: { color: "#38BDF8", width: 2.5, dash: "dash" },
      });
    }
    global.Plotly.newPlot(elId, traces, makeLayout({
      title: { text: `${yLbl} vs ${xLbl}`, font: { size: 13.5, color: "#F1F5F9" }, x: 0.02 },
      xaxis: { type: "linear", title: xLbl },
      yaxis: { type: "linear", title: yLbl },
      height: 390,
      margin: { t: 48, b: 56, l: 58, r: 18 },
      legend: { orientation: "h", y: 1.03, yanchor: "bottom", x: 0.78, xanchor: "right" },
    }), PLOTLY_CFG);
  }

  function plotFeatureImportance(elId, featImp) {
    if (!global.Plotly || !featImp || !featImp.length) return;
    const sorted = [...featImp].sort((a, b) => Number(a.ridge_abs_beta) - Number(b.ridge_abs_beta));
    global.Plotly.newPlot(elId, [{
      x: sorted.map((r) => Number(r.ridge_abs_beta)),
      y: sorted.map((r) => r.feature),
      type: "bar",
      orientation: "h",
      marker: { color: "#38BDF8" },
    }], makeLayout({
      title: { text: "Top Features (Standardized Ridge |Beta|)", font: { size: 14, color: "#F1F5F9" }, x: 0.02 },
      xaxis: { type: "linear", title: "|Beta|" },
      yaxis: { type: "category", automargin: true },
      height: 350,
      margin: { t: 48, b: 36, l: 16, r: 18 },
    }), PLOTLY_CFG);
  }

  global.ProCharts = {
    renderWinGauge,
    plotMatchupDist,
    plotPosComparison,
    plotPowerOdds,
    plotHistoryTrajectory,
    plotHistoryQuadrant,
    plotHistoryLuck,
    plotHistoryHeatmap,
    plotDraftQuadrant,
    plotDraftCurve,
    plotFeatureImportance,
  };
})(window);
