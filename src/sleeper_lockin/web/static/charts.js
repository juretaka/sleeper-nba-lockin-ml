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

  let _gaugeUid = 0;

  function renderWinGauge(container, winProb, lowProb, highProb, marginSd, title = "Matchup Win Odds & Uncertainty") {
    const el = typeof container === "string" ? document.querySelector(container) : container;
    if (!el) return;
    if (winProb === null || winProb === undefined) {
      el.innerHTML = `<div class="kpi-lbl">Matchup Win Odds</div><div class="kpi-val kpi-cyan">BYE WEEK</div><div class="kpi-sub">No opponent this week</div>`;
      return;
    }
    const p = Math.max(0, Math.min(1, Number(winProb)));
    const pct = p * 100;
    const pLo = (lowProb !== null && lowProb !== undefined) ? Math.max(0, Math.min(p, Number(lowProb))) : p;
    const pHi = (highProb !== null && highProb !== undefined) ? Math.min(1, Math.max(p, Number(highProb))) : p;
    const pctLo = Math.round(pLo * 100);
    const pctHi = Math.round(pHi * 100);

    const cx = 120, cy = 110, r = 78;
    const pt = (prob, rad) => {
      const a = Math.PI * (1 - prob);
      return [cx + rad * Math.cos(a), cy - rad * Math.sin(a)];
    };

    const [x0, y0] = pt(0, r);
    const [x1, y1] = pt(1, r);
    const [xp, yp] = pt(p, r);
    const [xLo, yLo] = pt(pLo, r);
    const [xHi, yHi] = pt(pHi, r);

    // Uncertainty cone wedge + highlight arc
    const hasCone = (pHi - pLo) >= 0.008;
    const wedgePath = hasCone
      ? `M ${cx} ${cy} L ${xLo.toFixed(1)} ${yLo.toFixed(1)} A ${r} ${r} 0 0 1 ${xHi.toFixed(1)} ${yHi.toFixed(1)} Z`
      : "";
    const rangeArcPath = hasCone
      ? `M ${xLo.toFixed(1)} ${yLo.toFixed(1)} A ${r} ${r} 0 0 1 ${xHi.toFixed(1)} ${yHi.toFixed(1)}`
      : "";

    const needleDeg = (p - 0.5) * 180;
    const spreadPct = Math.max(0, (pHi - pLo) * 100);
    const jitterDeg = spreadPct >= 1 ? Math.min(4.2, Math.max(0.5, spreadPct * 0.14)) : 0;
    const color = pct >= 58 ? "#10B981" : (pct >= 42 ? "#F59E0B" : "#F43F5E");

    const ticks = [0, 0.25, 0.5, 0.75, 1.0].map((tp) => {
      const [tx1, ty1] = pt(tp, r + 5);
      const [tx2, ty2] = pt(tp, r + 10);
      const [lx, ly] = pt(tp, r + 20);
      const anchor = tp < 0.2 ? "end" : (tp > 0.8 ? "start" : "middle");
      return `
        <line x1="${tx1.toFixed(1)}" y1="${ty1.toFixed(1)}" x2="${tx2.toFixed(1)}" y2="${ty2.toFixed(1)}" stroke="rgba(148,163,184,0.45)" stroke-width="1.3" />
        <text x="${lx.toFixed(1)}" y="${(ly + 3).toFixed(1)}" text-anchor="${anchor}" fill="#7C8EA6" font-size="9.5" font-family="JetBrains Mono, monospace">${Math.round(tp * 100)}%</text>
      `;
    }).join("");

    const rangeTxt = `Range: ${pctLo}% – ${pctHi}%`;
    const sdTxt = (marginSd !== null && marginSd !== undefined) ? `Margin SD ±${Number(marginSd).toFixed(1)} pts` : "";
    const gradId = `nytWinGrad_${++_gaugeUid}`;

    el.innerHTML = `
      <div style="text-align:center;width:100%;">
        <div class="kpi-lbl" style="margin-bottom:2px;">${title}</div>
        <svg viewBox="0 0 240 128" style="width:100%;max-width:240px;overflow:visible;">
          <defs>
            <linearGradient id="${gradId}" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stop-color="#F43F5E" />
              <stop offset="46%" stop-color="#F59E0B" />
              <stop offset="68%" stop-color="#38BDF8" />
              <stop offset="100%" stop-color="#10B981" />
            </linearGradient>
          </defs>
          <!-- Muted full gradient track -->
          <path d="M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${r} ${r} 0 0 1 ${x1.toFixed(1)} ${y1.toFixed(1)}"
                fill="none" stroke="url(#${gradId})" stroke-opacity="0.28" stroke-width="13" stroke-linecap="round" />
          <!-- Active gradient arc up to winProb -->
          ${p > 0.01 ? `<path d="M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${r} ${r} 0 0 1 ${xp.toFixed(1)} ${yp.toFixed(1)}"
                fill="none" stroke="url(#${gradId})" stroke-opacity="0.92" stroke-width="13" stroke-linecap="round" />` : ""}
          <!-- Uncertainty Cone Wedge + Highlighted Range Band -->
          ${hasCone ? `<path d="${wedgePath}" fill="${color}" fill-opacity="0.14" />` : ""}
          ${hasCone ? `<path d="${rangeArcPath}" fill="none" stroke="#F8FAFC" stroke-opacity="0.72" stroke-width="4" stroke-linecap="round" />` : ""}
          ${ticks}
          <!-- NYT Animated Needle -->
          <g style="transform: rotate(${needleDeg.toFixed(2)}deg); transform-origin: ${cx}px ${cy}px;">
            <g class="nyt-needle-jitter" style="transform-origin: ${cx}px ${cy}px; --jitter-deg: ${jitterDeg.toFixed(2)}deg;">
              <polygon points="${cx - 2.6},${cy} ${cx + 2.6},${cy} ${cx},${cy - r + 4}" fill="#F8FAFC" />
              <circle cx="${cx}" cy="${cy - r + 5}" r="2.6" fill="${color}" stroke="#F8FAFC" stroke-width="1" />
            </g>
          </g>
          <circle cx="${cx}" cy="${cy}" r="6" fill="#0F172A" stroke="#F8FAFC" stroke-width="2.2" />
        </svg>
        <div class="gauge-headline" style="color:${color};">${pct.toFixed(1)}%</div>
        <div class="gauge-range-pill">${rangeTxt}</div>
        ${sdTxt ? `<div class="gauge-sd-sub">${sdTxt}</div>` : ""}
      </div>`;
  }

  function computeDensityCurve(samples, gMin, gMax, nPts = 92) {
    const arr = (samples || []).map(Number).filter(Number.isFinite);
    if (arr.length < 2) {
      const m = arr[0] || 0;
      return { x: [m - 5, m, m + 5], y: [0, 10, 0] };
    }
    let sum = 0, sum2 = 0;
    for (let i = 0; i < arr.length; i++) {
      sum += arr[i];
      sum2 += arr[i] * arr[i];
    }
    const mean = sum / arr.length;
    const sd = Math.sqrt(Math.max(1.0, sum2 / arr.length - mean * mean));
    const bw = Math.max(2.2, 1.06 * sd * Math.pow(arr.length, -0.2));
    const step = (gMax - gMin) / Math.max(10, nPts - 1);
    const invNorm = 1 / (arr.length * bw * Math.sqrt(2 * Math.PI));
    const x = [], y = [];
    for (let k = 0; k < nPts; k++) {
      const xv = gMin + k * step;
      let acc = 0;
      for (let i = 0; i < arr.length; i++) {
        const z = (xv - arr[i]) / bw;
        if (z > -4.5 && z < 4.5) acc += Math.exp(-0.5 * z * z);
      }
      x.push(Number(xv.toFixed(1)));
      y.push(Number((acc * invNorm * 100.0).toFixed(3)));
    }
    return { x, y };
  }

  function hexToRgba(hex, alpha) {
    const h = String(hex || "#38BDF8").replace("#", "");
    const r = parseInt(h.slice(0, 2), 16) || 56;
    const g = parseInt(h.slice(2, 4), 16) || 189;
    const b = parseInt(h.slice(4, 6), 16) || 248;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  function plotMatchupDist(elId, matchup) {
    if (!global.Plotly || !matchup.opp) return;
    const allPts = [...(matchup.my.draws || []), ...(matchup.opp.draws || [])].map(Number).filter(Number.isFinite);
    const minX = allPts.length ? Math.min(...allPts) - 10 : 120;
    const maxX = allPts.length ? Math.max(...allPts) + 10 : 280;
    const cMy = computeDensityCurve(matchup.my.draws, minX, maxX);
    const cOpp = computeDensityCurve(matchup.opp.draws, minX, maxX);
    const wpTxt = matchup.win_prob != null ? ` · ${(matchup.win_prob * 100).toFixed(1)}% Win Odds` : "";
    const mTxt = matchup.margin_mean != null ? ` (${matchup.margin_mean >= 0 ? "+" : ""}${Number(matchup.margin_mean).toFixed(1)} Margin)` : "";

    const traces = [
      {
        x: cMy.x,
        y: cMy.y,
        type: "scatter",
        mode: "lines",
        fill: "tozeroy",
        fillcolor: "rgba(56, 189, 248, 0.22)",
        line: { color: "#38BDF8", width: 2.6, shape: "spline" },
        name: `${matchup.my.display_name} (${Number(matchup.my.mean).toFixed(1)} · P10–90 ${Number(matchup.my.p10).toFixed(0)}–${Number(matchup.my.p90).toFixed(0)})`,
        hovertemplate: "%{fullData.name}<br>Score: %{x:.1f} FPTS<br>Density: %{y:.2f}%<extra></extra>",
      },
      {
        x: cOpp.x,
        y: cOpp.y,
        type: "scatter",
        mode: "lines",
        fill: "tozeroy",
        fillcolor: "rgba(249, 115, 22, 0.16)",
        line: { color: "#F97316", width: 2.4, shape: "spline" },
        name: `${matchup.opp.display_name} (${Number(matchup.opp.mean).toFixed(1)} · P10–90 ${Number(matchup.opp.p10).toFixed(0)}–${Number(matchup.opp.p90).toFixed(0)})`,
        hovertemplate: "%{fullData.name}<br>Score: %{x:.1f} FPTS<br>Density: %{y:.2f}%<extra></extra>",
      },
    ];
    const layout = makeLayout({
      title: { text: `Simulated Score Distributions (40k Trials)${wpTxt}${mTxt}`, font: { size: 14, color: "#F1F5F9" }, x: 0.02 },
      xaxis: { type: "linear", title: "Final Weekly FPTS" },
      yaxis: { type: "linear", title: "Probability Density (%)" },
      height: 310,
      margin: { t: 58, b: 42, l: 54, r: 18 },
      legend: { orientation: "h", y: 1.03, yanchor: "bottom", x: 1, xanchor: "right" },
      shapes: [
        { type: "line", x0: matchup.my.mean, x1: matchup.my.mean, y0: 0, y1: 1, yref: "paper", line: { color: "#38BDF8", width: 1.8, dash: "dash" } },
        { type: "line", x0: matchup.opp.mean, x1: matchup.opp.mean, y0: 0, y1: 1, yref: "paper", line: { color: "#F97316", width: 1.8, dash: "dash" } },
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

  function plotMultiTeamDist(elId, teamsList) {
    if (!global.Plotly || !Array.isArray(teamsList) || teamsList.length === 0) return;
    const palette = [
      "#38BDF8", "#F97316", "#10B981", "#A78BFA", "#F43F5E",
      "#FBBF24", "#2DD4BF", "#FB7185", "#60A5FA", "#34D399",
    ];
    const allPts = teamsList.flatMap((t) => t.draws_sample || []).map(Number).filter(Number.isFinite);
    const minX = allPts.length ? Math.min(...allPts) - 10 : 120;
    const maxX = allPts.length ? Math.max(...allPts) + 10 : 280;
    const traces = [];
    const shapes = [];
    teamsList.forEach((t, idx) => {
      const col = palette[idx % palette.length];
      const curve = computeDensityCurve(t.draws_sample || [], minX, maxX);
      traces.push({
        x: curve.x,
        y: curve.y,
        type: "scatter",
        mode: "lines",
        fill: "tozeroy",
        fillcolor: hexToRgba(col, teamsList.length <= 2 ? 0.20 : 0.11),
        line: { color: col, width: teamsList.length <= 2 ? 2.6 : 2.1, shape: "spline" },
        name: `${t.display_name} (${Number(t.mean).toFixed(1)} · ${Number(t.p10).toFixed(0)}–${Number(t.p90).toFixed(0)})`,
        hovertemplate: "%{fullData.name}<br>Score: %{x:.1f} FPTS<br>Density: %{y:.2f}%<extra></extra>",
      });
      shapes.push({
        type: "line",
        x0: Number(t.mean),
        x1: Number(t.mean),
        y0: 0,
        y1: 1,
        yref: "paper",
        line: { color: col, width: 1.6, dash: "dash" },
      });
    });
    const titleStr = teamsList.length === 2
      ? `${teamsList[0].display_name} vs ${teamsList[1].display_name} — Correlated Density Curves`
      : `Multi-Team Comparison (${teamsList.length} Teams) — Correlated Density Curves`;
    global.Plotly.newPlot(elId, traces, makeLayout({
      title: { text: titleStr, font: { size: 14, color: "#F1F5F9" }, x: 0.02 },
      xaxis: { type: "linear", title: "Projected Weekly Fantasy Points" },
      yaxis: { type: "linear", title: "Probability Density (%)" },
      shapes,
      height: 320,
      margin: { t: 60, b: 42, l: 54, r: 18 },
      legend: { orientation: "h", y: 1.03, yanchor: "bottom", x: 1, xanchor: "right" },
    }), PLOTLY_CFG);
  }

  global.ProCharts = {
    renderWinGauge,
    plotMatchupDist,
    plotMultiTeamDist,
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
