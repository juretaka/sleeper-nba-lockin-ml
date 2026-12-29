/* Charts & SVG Gauge Helpers for Sleeper Lock-In Pro */
(function (global) {
  "use strict";

  const PLOTLY_CFG = { responsive: true, displayModeBar: false, doubleClick: "reset", scrollZoom: false };

  function makeLayout(overrides) {
    const ov = overrides || {};
    return {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#0E1621",
      font: { family: "'DM Sans', system-ui, sans-serif", color: "#C5D2E0", size: 12 },
      dragmode: "zoom",
      hoverlabel: {
        bgcolor: "#0D141C",
        bordercolor: "#364B63",
        font: { family: "'JetBrains Mono', monospace", size: 11.5, color: "#F4F7FA" },
      },
      margin: { t: 48, b: 40, l: 52, r: 18, ...(ov.margin || {}) },
      ...ov,
      xaxis: {
        gridcolor: "rgba(148, 163, 184, 0.09)",
        zerolinecolor: "rgba(148, 163, 184, 0.18)",
        showspikes: true,
        spikemode: "across",
        spikethickness: 1,
        spikedash: "dot",
        spikecolor: "rgba(56, 189, 248, 0.42)",
        automargin: true,
        ...(ov.xaxis || {}),
      },
      yaxis: {
        gridcolor: "rgba(148, 163, 184, 0.09)",
        zerolinecolor: "rgba(148, 163, 184, 0.18)",
        automargin: true,
        ...(ov.yaxis || {}),
      },
    };
  }

  function _attachChartToolbar(elId) {
    const el = typeof elId === "string" ? document.getElementById(elId) : elId;
    if (!el || !el.parentElement || !global.Plotly) return;
    const parent = el.parentElement;
    const key = el.id || "plot";
    let bar = parent.querySelector(`.ck-chart-toolbar[data-for="${key}"]`);
    if (bar) {
      // Sync Pan button state on re-render
      const panBtn = bar.querySelector('[data-zoom-act="pan"]');
      if (panBtn) {
        const isPan = Boolean(el._fullLayout && el._fullLayout.dragmode === "pan");
        panBtn.classList.toggle("active", isPan);
        panBtn.setAttribute("aria-pressed", isPan ? "true" : "false");
      }
      return;
    }
    bar = document.createElement("div");
    bar.className = "ck-chart-toolbar";
    bar.dataset.for = key;
    bar.innerHTML = `
      <span class="ck-chart-toolbar-hint">Drag to zoom · Double-click to reset</span>
      <div class="ck-chart-toolbar-btns" role="group" aria-label="Chart zoom controls">
        <button type="button" class="ck-zoom-btn" data-zoom-act="in" title="Zoom in">Zoom +</button>
        <button type="button" class="ck-zoom-btn" data-zoom-act="out" title="Zoom out">Zoom −</button>
        <button type="button" class="ck-zoom-btn" data-zoom-act="pan" aria-pressed="false" title="Toggle pan mode">Pan</button>
        <button type="button" class="ck-zoom-btn" data-zoom-act="reset" title="Reset view">Reset</button>
      </div>`;
    parent.insertBefore(bar, el);

    const applyScale = (factor) => {
      const fl = el._fullLayout;
      if (!fl) return;
      const update = {};
      ["xaxis", "yaxis", "yaxis2", "yaxis3"].forEach((axName) => {
        const ax = fl[axName];
        if (!ax || !Array.isArray(ax.range) || ax.range.length !== 2) return;
        const a0 = Number(ax.range[0]);
        const a1 = Number(ax.range[1]);
        if (!Number.isFinite(a0) || !Number.isFinite(a1) || a0 === a1) return;
        const mid = (a0 + a1) / 2;
        const half = ((a1 - a0) / 2) * factor;
        update[`${axName}.range`] = [mid - half, mid + half];
        update[`${axName}.autorange`] = false;
      });
      if (Object.keys(update).length) global.Plotly.relayout(el, update);
    };

    bar.querySelectorAll("[data-zoom-act]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const act = btn.dataset.zoomAct;
        if (act === "in") applyScale(0.75);
        else if (act === "out") applyScale(1.33);
        else if (act === "pan") {
          const isPan = Boolean(el._fullLayout && el._fullLayout.dragmode === "pan");
          const nextMode = isPan ? "zoom" : "pan";
          global.Plotly.relayout(el, { dragmode: nextMode });
          btn.classList.toggle("active", nextMode === "pan");
          btn.setAttribute("aria-pressed", nextMode === "pan" ? "true" : "false");
        } else if (act === "reset") {
          const update = { dragmode: "zoom" };
          const fl = el._fullLayout || {};
          ["xaxis", "yaxis", "yaxis2", "yaxis3"].forEach((axName) => {
            if (fl[axName]) update[`${axName}.autorange`] = true;
          });
          global.Plotly.relayout(el, update);
          const panBtn = bar.querySelector('[data-zoom-act="pan"]');
          if (panBtn) {
            panBtn.classList.remove("active");
            panBtn.setAttribute("aria-pressed", "false");
          }
        }
      });
    });
  }

  function isCompactPlot(elId) {
    const el = typeof elId === "string" ? document.getElementById(elId) : elId;
    const w = (el && el.clientWidth) || global.innerWidth || 900;
    return w < 620;
  }

  function _reservePlotHeight(elId, heightPx) {
    const el = typeof elId === "string" ? document.getElementById(elId) : elId;
    if (el && Number.isFinite(heightPx) && heightPx > 0) {
      el.style.minHeight = `${heightPx}px`;
      el.style.height = `${heightPx}px`;
    }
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
        <text x="${lx.toFixed(1)}" y="${(ly + 3).toFixed(1)}" text-anchor="${anchor}" fill="#8FA3B8" font-size="11" font-family="JetBrains Mono, monospace">${Math.round(tp * 100)}%</text>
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
              <stop offset="0%" stop-color="#FB7185" />
              <stop offset="46%" stop-color="#F59E0B" />
              <stop offset="68%" stop-color="#38BDF8" />
              <stop offset="100%" stop-color="#31CF8E" />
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
          <circle cx="${cx}" cy="${cy}" r="6" fill="#0D141C" stroke="#F8FAFC" stroke-width="2.2" />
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

  function _renderDistSvg(el, matchup, cMy, cOpp, minX, maxX, titleText) {
    if (!el) return;
    const W = 900, H = 280, ml = 54, mr = 24, mt = 48, mb = 38;
    const pw = W - ml - mr, ph = H - mt - mb;
    const maxY = Math.max(0.5, ...cMy.y, ...cOpp.y) * 1.12;
    const sx = (v) => ml + ((v - minX) / Math.max(1, maxX - minX)) * pw;
    const sy = (v) => mt + ph - (v / maxY) * ph;
    const poly = (c) => {
      const pts = c.x.map((xv, i) => `${sx(xv).toFixed(1)},${sy(c.y[i]).toFixed(1)}`).join(" ");
      const area = `${sx(c.x[0]).toFixed(1)},${(mt + ph).toFixed(1)} ${pts} ${sx(c.x[c.x.length - 1]).toFixed(1)},${(mt + ph).toFixed(1)}`;
      return { pts, area };
    };
    const pMy = poly(cMy), pOpp = poly(cOpp);
    const xTicks = 5;
    let gridHtml = "";
    for (let i = 0; i <= xTicks; i++) {
      const xv = minX + (i / xTicks) * (maxX - minX);
      const px = sx(xv);
      gridHtml += `<line x1="${px.toFixed(1)}" y1="${mt}" x2="${px.toFixed(1)}" y2="${mt + ph}" stroke="rgba(148,163,184,0.12)" />`;
      gridHtml += `<text x="${px.toFixed(1)}" y="${H - 14}" text-anchor="middle" fill="#8FA3B8" font-size="12">${xv.toFixed(0)}</text>`;
    }
    const myMx = sx(Number(matchup.my.mean || 0)), oppMx = sx(Number(matchup.opp.mean || 0));
    el.innerHTML = `
      <div style="width:100%;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
          <b style="font-size:13.5px;color:#F4F7FA;">${titleText}</b>
          <div style="display:flex;gap:14px;font-size:12px;color:#C5D2E0;">
            <span><span style="color:#31CF8E;">●</span> ${matchup.my.display_name} (${Number(matchup.my.mean).toFixed(1)} · P10–90 ${Number(matchup.my.p10).toFixed(0)}–${Number(matchup.my.p90).toFixed(0)})</span>
            <span><span style="color:#FB7185;">●</span> ${matchup.opp.display_name} (${Number(matchup.opp.mean).toFixed(1)} · P10–90 ${Number(matchup.opp.p10).toFixed(0)}–${Number(matchup.opp.p90).toFixed(0)})</span>
          </div>
        </div>
        <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;background:#101923;border-radius:6px;">
          ${gridHtml}
          <polygon points="${pOpp.area}" fill="rgba(251,113,133,0.16)" />
          <polyline points="${pOpp.pts}" fill="none" stroke="#FB7185" stroke-width="2.4" />
          <polygon points="${pMy.area}" fill="rgba(49,207,142,0.20)" />
          <polyline points="${pMy.pts}" fill="none" stroke="#31CF8E" stroke-width="2.6" />
          <line x1="${myMx.toFixed(1)}" y1="${mt}" x2="${myMx.toFixed(1)}" y2="${mt + ph}" stroke="#31CF8E" stroke-width="1.6" stroke-dasharray="5,4" />
          <line x1="${oppMx.toFixed(1)}" y1="${mt}" x2="${oppMx.toFixed(1)}" y2="${mt + ph}" stroke="#FB7185" stroke-width="1.6" stroke-dasharray="5,4" />
          <text x="${W / 2}" y="${H - 2}" text-anchor="middle" fill="#8FA3B8" font-size="12">Final Weekly FPTS</text>
        </svg>
      </div>`;
  }

  function plotMatchupDist(elId, matchup, overlayScenarios = []) {
    const el = document.getElementById(elId);
    if (!el || !matchup || !matchup.opp) return;
    const compact = isCompactPlot(el);
    const overlays = Array.isArray(overlayScenarios) ? overlayScenarios.filter((s) => s && Array.isArray(s.draws) && s.draws.length > 0) : [];

    if (overlays.length > 0 && global.Plotly) {
      const allPts = [...(matchup.opp.draws || [])];
      overlays.forEach((s) => allPts.push(...s.draws));
      const cleanPts = allPts.map(Number).filter(Number.isFinite);
      const minX = cleanPts.length ? Math.min(...cleanPts) - 10 : 120;
      const maxX = cleanPts.length ? Math.max(...cleanPts) + 10 : 280;
      const cOpp = computeDensityCurve(matchup.opp.draws, minX, maxX);
      const traces = [
        {
          x: cOpp.x,
          y: cOpp.y,
          type: "scatter",
          mode: "lines",
          fill: "tozeroy",
          fillcolor: "rgba(249, 115, 22, 0.10)",
          line: { color: "#F97316", width: 2.0, dash: "dot", shape: "spline" },
          name: `${matchup.opp.display_name} (${Number(matchup.opp.mean).toFixed(1)})`,
          hovertemplate: "%{fullData.name}<br>Score: %{x:.1f} FPTS<br>Density: %{y:.2f}%<extra></extra>",
        },
      ];
      const shapes = [
        { type: "line", x0: matchup.opp.mean, x1: matchup.opp.mean, y0: 0, y1: 1, yref: "paper", line: { color: "#F97316", width: 1.4, dash: "dot" } },
      ];
      overlays.forEach((s) => {
        const c = computeDensityCurve(s.draws, minX, maxX);
        const col = s.color || "#38BDF8";
        const wpTxt = s.winProbTxt ? `${s.winProbTxt} · ` : "";
        traces.push({
          x: c.x,
          y: c.y,
          type: "scatter",
          mode: "lines",
          fill: "tozeroy",
          fillcolor: hexToRgba(col, s.isActive ? 0.16 : 0.08),
          line: { color: col, width: s.isActive ? 3.0 : 2.2, shape: "spline" },
          name: `${s.label} (${wpTxt}EV ${Number(s.mean).toFixed(1)})`,
          hovertemplate: `${s.label}<br>Score: %{x:.1f} FPTS<br>Density: %{y:.2f}%<extra></extra>`,
        });
        shapes.push({
          type: "line",
          x0: s.mean,
          x1: s.mean,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: col, width: s.isActive ? 2.0 : 1.4, dash: "dash" },
        });
      });
      const layout = makeLayout({
        title: {
          text: compact
            ? `Scenario Overlay (${overlays.length} vs ${matchup.opp.display_name})`
            : `Scenario Distribution Overlay (${overlays.length} Scenarios vs ${matchup.opp.display_name})`,
          font: { size: compact ? 12.5 : 14, color: "#F1F5F9" },
          x: 0.02,
        },
        xaxis: { type: "linear", title: { text: "Final Weekly FPTS", standoff: 8 }, automargin: true },
        yaxis: { type: "linear", title: { text: compact ? "Density (%)" : "Probability Density (%)", standoff: 6 }, automargin: true },
        height: compact ? 420 : 390,
        margin: compact ? { t: 40, b: 116, l: 50, r: 10 } : { t: 48, b: 96, l: 60, r: 18 },
        legend: compact
          ? { orientation: "h", y: -0.28, yanchor: "top", x: 0.5, xanchor: "center", font: { size: 11 } }
          : { orientation: "h", y: -0.26, yanchor: "top", x: 0.5, xanchor: "center", font: { size: 11.5 } },
        shapes,
      });
      _reservePlotHeight(elId, compact ? 420 : 390);
      global.Plotly.newPlot(elId, traces, layout, PLOTLY_CFG);
      _attachChartToolbar(elId);
      return;
    }

    const allPts = [...(matchup.my.draws || []), ...(matchup.opp.draws || [])].map(Number).filter(Number.isFinite);
    const minX = allPts.length ? Math.min(...allPts) - 10 : 120;
    const maxX = allPts.length ? Math.max(...allPts) + 10 : 280;
    const cMy = computeDensityCurve(matchup.my.draws, minX, maxX);
    const cOpp = computeDensityCurve(matchup.opp.draws, minX, maxX);
    const wpTxt = matchup.win_prob != null ? ` · ${(matchup.win_prob * 100).toFixed(1)}% Win Odds` : "";
    const mTxt = matchup.margin_mean != null ? ` (${matchup.margin_mean >= 0 ? "+" : ""}${Number(matchup.margin_mean).toFixed(1)} Margin)` : "";
    const titleText = compact
      ? `Score Distributions${wpTxt}`
      : `Simulated Score Distributions (40k Trials)${wpTxt}${mTxt}`;
    if (!global.Plotly) {
      _renderDistSvg(el, matchup, cMy, cOpp, minX, maxX, titleText);
      return;
    }

    const myRngLbl = compact
      ? `${Number(matchup.my.p10).toFixed(0)}–${Number(matchup.my.p90).toFixed(0)}`
      : `P10–90 ${Number(matchup.my.p10).toFixed(0)}–${Number(matchup.my.p90).toFixed(0)}`;
    const oppRngLbl = compact
      ? `${Number(matchup.opp.p10).toFixed(0)}–${Number(matchup.opp.p90).toFixed(0)}`
      : `P10–90 ${Number(matchup.opp.p10).toFixed(0)}–${Number(matchup.opp.p90).toFixed(0)}`;

    const traces = [
      {
        x: cMy.x,
        y: cMy.y,
        type: "scatter",
        mode: "lines",
        fill: "tozeroy",
        fillcolor: "rgba(56, 189, 248, 0.22)",
        line: { color: "#38BDF8", width: 2.6, shape: "spline" },
        name: `${matchup.my.display_name} (${Number(matchup.my.mean).toFixed(1)} · ${myRngLbl})`,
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
        name: `${matchup.opp.display_name} (${Number(matchup.opp.mean).toFixed(1)} · ${oppRngLbl})`,
        hovertemplate: "%{fullData.name}<br>Score: %{x:.1f} FPTS<br>Density: %{y:.2f}%<extra></extra>",
      },
    ];
    const layout = makeLayout({
      title: {
        text: titleText,
        font: { size: compact ? 12 : 14, color: "#F4F7FA" },
        x: 0.02,
        y: 0.96,
        yref: "container",
        yanchor: "top",
      },
      xaxis: { type: "linear", title: { text: "Final Weekly FPTS", standoff: 10 }, automargin: true },
      yaxis: { type: "linear", title: { text: compact ? "Density (%)" : "Probability Density (%)", standoff: 6 }, automargin: true },
      height: compact ? 355 : 340,
      margin: compact ? { t: 42, b: 104, l: 50, r: 10 } : { t: 48, b: 84, l: 60, r: 18 },
      legend: compact
        ? { orientation: "h", y: -0.32, yanchor: "top", x: 0.5, xanchor: "center", font: { size: 11 } }
        : { orientation: "h", y: -0.26, yanchor: "top", x: 0.5, xanchor: "center", font: { size: 11.5 } },
      shapes: [
        { type: "line", x0: matchup.my.mean, x1: matchup.my.mean, y0: 0, y1: 1, yref: "paper", line: { color: "#38BDF8", width: 1.8, dash: "dash" } },
        { type: "line", x0: matchup.opp.mean, x1: matchup.opp.mean, y0: 0, y1: 1, yref: "paper", line: { color: "#F97316", width: 1.8, dash: "dash" } },
      ],
    });
    _reservePlotHeight(elId, compact ? 355 : 340);
    global.Plotly.newPlot(elId, traces, layout, PLOTLY_CFG);
    _attachChartToolbar(elId);
  }

  function plotPosComparison(elId, teamName, posRows) {
    if (!global.Plotly || !posRows || !posRows.length) return;
    const compact = isCompactPlot(elId);
    const groups = posRows.map((r) => r.group);
    const traces = [
      { y: groups, x: posRows.map((r) => Number(r.team_ev) || 0), name: teamName || "Your Team", type: "bar", orientation: "h", marker: { color: "#38BDF8" } },
      { y: groups, x: posRows.map((r) => Number(r.league_avg_ev) || 0), name: "League Avg", type: "bar", orientation: "h", marker: { color: "#475569" } },
    ];
    const h = compact ? 330 : 310;
    _reservePlotHeight(elId, h);
    global.Plotly.newPlot(elId, traces, makeLayout({
      barmode: "group",
      title: { text: compact ? "Positional Strength vs Avg" : "Positional Strength vs. League Average (Weekly EV)", font: { size: compact ? 12.5 : 14, color: "#F1F5F9" }, x: 0.02, y: 0.96, yref: "container", yanchor: "top" },
      xaxis: { type: "linear", title: { text: "Weekly EV", standoff: 8 }, automargin: true },
      yaxis: { type: "category", automargin: true },
      height: h,
      margin: compact ? { t: 42, b: 112, l: 16, r: 10 } : { t: 46, b: 96, l: 16, r: 16 },
      legend: { orientation: "h", y: compact ? -0.34 : -0.30, yanchor: "top", x: 0.5, xanchor: "center", font: { size: 11 } },
    }), PLOTLY_CFG);
  }

  function plotPowerOdds(elId, rows) {
    if (!global.Plotly || !rows || !rows.length) return;
    const compact = isCompactPlot(elId);
    const teams = rows.map((r) => r.team);
    const traces = [
      { x: teams, y: rows.map((r) => Number(r.playoff_pct) || 0), name: "Playoff %", type: "bar", marker: { color: "#38BDF8" } },
      { x: teams, y: rows.map((r) => Number(r.bye_pct) || 0), name: "Top-2 Bye %", type: "bar", marker: { color: "#60A5FA" } },
      { x: teams, y: rows.map((r) => Number(r.champ_pct) || 0), name: "Championship %", type: "bar", marker: { color: "#31CF8E" } },
    ];
    const h = compact ? 375 : 350;
    _reservePlotHeight(elId, h);
    global.Plotly.newPlot(elId, traces, makeLayout({
      barmode: "group",
      title: { text: compact ? "Playoff, Bye & Champ Odds" : "Playoff, First-Round Bye & Championship Probabilities", font: { size: compact ? 12.5 : 14, color: "#F4F7FA" }, x: 0.02, y: 0.96, yref: "container", yanchor: "top" },
      xaxis: { type: "category", automargin: true },
      yaxis: { type: "linear", title: "Probability %", range: [0, 105] },
      height: h,
      margin: compact ? { t: 42, b: 108, l: 42, r: 10 } : { t: 46, b: 84, l: 54, r: 18 },
      legend: { orientation: "h", y: compact ? -0.26 : -0.24, yanchor: "top", x: 0.5, xanchor: "center", font: { size: 11 } },
    }), PLOTLY_CFG);
  }

  function plotHistoryTrajectory(elId, weeklyRows, metricKey, myTeamName) {
    if (!global.Plotly || !weeklyRows || !weeklyRows.length) return;
    const compact = isCompactPlot(elId);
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
          name: compact ? "Full-Roster Max" : "Full-Roster Legal Max (Incl. Bench)",
          mode: "lines+markers",
          line: { color: "#60A5FA", width: 2.2, dash: "dot" },
        });
      }
      traces.push(
        { x, y: sel.map((r) => Number(r.oracle_max_pts)), name: "Starter Oracle Max", mode: "lines+markers", line: { color: "#38BDF8", width: 2.5, dash: "dash" } },
        { x, y: sel.map((r) => Number(r.points)), name: compact ? "Actual Score" : "Actual Lock-In Score", mode: "lines+markers", fill: "tonexty", fillcolor: "rgba(56,189,248,0.12)", line: { color: "#10B981", width: 3.2 } },
        { x, y: sel.map((r) => Number(r.passive_pts)), name: compact ? "Passive Baseline" : "Passive Final-Game Baseline", mode: "lines+markers", line: { color: "#94A3B8", width: 2, dash: "dot" } }
      );
      const h = compact ? 405 : 375;
      _reservePlotHeight(elId, h);
      global.Plotly.newPlot(elId, traces, makeLayout({
        title: { text: compact ? `${myTeamName}: Actual vs Max` : `${myTeamName}: Actual vs Starter Max, Full-Roster Slot Max & Passive`, font: { size: compact ? 12.5 : 14, color: "#F1F5F9" }, x: 0.02, y: 0.96, yref: "container", yanchor: "top" },
        xaxis: { type: "category", automargin: true },
        yaxis: { type: "linear", title: "Weekly FPTS" },
        height: h,
        margin: compact ? { t: 42, b: 108, l: 42, r: 10 } : { t: 46, b: 84, l: 56, r: 18 },
        legend: { orientation: "h", y: compact ? -0.26 : -0.22, yanchor: "top", x: 0.5, xanchor: "center", font: { size: 11 } },
      }), PLOTLY_CFG);
    _attachChartToolbar(elId);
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
    const h = compact ? 430 : 400;
    _reservePlotHeight(elId, h);
    global.Plotly.newPlot(elId, traces, makeLayout({
      title: { text: `Trajectory — ${title}`, font: { size: compact ? 12.5 : 14, color: "#F1F5F9" }, x: 0.02, y: 0.96, yref: "container", yanchor: "top" },
      xaxis: { type: "category", automargin: true },
      yaxis,
      height: h,
      margin: compact ? { t: 42, b: 108, l: 42, r: 10 } : { t: 46, b: 84, l: 56, r: 18 },
      legend: { orientation: "h", y: compact ? -0.26 : -0.22, yanchor: "top", x: 0.5, xanchor: "center", font: { size: 11 } },
    }), PLOTLY_CFG);
  }

  function _smartScatterTextPositions(xs, ys, xRange, yRange, compact) {
    const xSpan = Math.max(1e-6, xRange[1] - xRange[0]);
    const ySpan = Math.max(1e-6, yRange[1] - yRange[0]);
    const pts = xs.map((x, i) => ({
      i,
      nx: (Number(x) - xRange[0]) / xSpan,
      ny: (Number(ys[i]) - yRange[0]) / ySpan,
    }));
    return pts.map((p) => {
      let h = "center";
      if (p.nx < (compact ? 0.36 : 0.22)) h = "right";
      else if (p.nx > (compact ? 0.64 : 0.78)) h = "left";
      let v = p.ny > 0.78 ? "bottom" : "top";
      if (v === "top") {
        const closeAbove = pts.some(
          (q) => q.i !== p.i && q.ny > p.ny && (q.ny - p.ny) < 0.16 && Math.abs(q.nx - p.nx) < 0.28
        );
        if (closeAbove && p.ny > 0.22) v = "bottom";
      }
      return `${v} ${h}`;
    });
  }

  function plotHistoryQuadrant(elId, sumRows, mode) {
    if (!global.Plotly || !sumRows || !sumRows.length) return;
    const compact = isCompactPlot(elId);
    let rows = sumRows, xKey, yKey, title, xTitle, yTitle;
    const hasLi = sumRows.some((r) => r.lockin_skill_pct !== null && r.lockin_skill_pct !== undefined);
    if (mode === "skill" && hasLi) {
      rows = sumRows.filter((r) => r.lockin_skill_pct !== null && r.avg_oracle_max !== null);
      xKey = "avg_oracle_max"; yKey = "lockin_skill_pct";
      title = compact ? "Skill % vs Roster Ceiling" : "Lock-In Skill % vs Theoretical Roster Ceiling";
      xTitle = "Avg Theoretical Max (Roster Ceiling)";
      yTitle = "Lock-In Skill % Above Passive";
    } else {
      xKey = "std_fpts"; yKey = "norm_weekly_fpts";
      title = compact ? "Scoring vs Volatility (SD)" : "Slot-Normalized Scoring vs Volatility (SD)";
      xTitle = "Weekly Std Dev";
      yTitle = "Normalized 9-Slot Weekly FPTS";
    }
    const xs = rows.map((r) => Number(r[xKey])).filter(Number.isFinite);
    const ys = rows.map((r) => Number(r[yKey])).filter(Number.isFinite);
    const meanX = xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
    const meanY = ys.reduce((a, b) => a + b, 0) / Math.max(1, ys.length);
    const minX = xs.length ? Math.min(...xs) : 0;
    const maxX = xs.length ? Math.max(...xs) : 100;
    const minY = ys.length ? Math.min(...ys) : 0;
    const maxY = ys.length ? Math.max(...ys) : 100;
    const padX = Math.max(2, (maxX - minX) * (compact ? 0.18 : 0.16));
    const padY = Math.max(1.5, (maxY - minY) * 0.18);
    const xRange = [minX - padX, maxX + padX];
    const yRange = [minY - padY * 0.8, maxY + padY];
    const rawX = rows.map((r) => Number(r[xKey]));
    const rawY = rows.map((r) => Number(r[yKey]));
    const textPositions = _smartScatterTextPositions(rawX, rawY, xRange, yRange, compact);
    const h = compact ? 340 : 360;
    _reservePlotHeight(elId, h);
    global.Plotly.newPlot(elId, [{
      x: rawX,
      y: rawY,
      text: rows.map((r) => r.manager),
      mode: "markers+text",
      textposition: textPositions,
      textfont: { size: 11, color: "#E2E8F0" },
      cliponaxis: true,
      marker: {
        size: 11,
        color: rows.map((r) => Number(r.allplay_win_pct)),
        colorscale: "Viridis",
        showscale: true,
        colorbar: { title: "AP%", thickness: compact ? 8 : 12 },
      },
    }], makeLayout({
      title: { text: title, font: { size: compact ? 12.5 : 13.5, color: "#F1F5F9" }, x: 0.02, y: 0.96, yref: "container", yanchor: "top" },
      xaxis: { type: "linear", title: xTitle, range: xRange },
      yaxis: { type: "linear", title: yTitle, range: yRange },
      height: h,
      margin: compact ? { t: 42, b: 54, l: 46, r: 10 } : { t: 46, b: 54, l: 58, r: 18 },
      shapes: [
        { type: "line", x0: meanX, x1: meanX, y0: 0, y1: 1, yref: "paper", line: { color: "#64748B", dash: "dash", width: 1 } },
        { type: "line", x0: 0, x1: 1, xref: "paper", y0: meanY, y1: meanY, line: { color: "#64748B", dash: "dash", width: 1 } },
      ],
    }), PLOTLY_CFG);
  }

  function plotHistoryLuck(elId, sumRows) {
    if (!global.Plotly || !sumRows || !sumRows.length) return;
    const compact = isCompactPlot(elId);
    const xs = sumRows.map((r) => Number(r.allplay_win_pct)).filter(Number.isFinite);
    const ys = sumRows.map((r) => Number(r.h2h_win_pct)).filter(Number.isFinite);
    const minX = xs.length ? Math.min(...xs) : 0;
    const maxX = xs.length ? Math.max(...xs) : 100;
    const minY = ys.length ? Math.min(...ys) : 0;
    const maxY = ys.length ? Math.max(...ys) : 100;
    const padX = Math.max(4, (maxX - minX) * (compact ? 0.18 : 0.16));
    const padY = Math.max(4, (maxY - minY) * 0.18);
    const xRange = [Math.max(-8, minX - padX), Math.min(108, maxX + padX)];
    const yRange = [Math.max(-8, minY - padY * 0.8), Math.min(108, maxY + padY)];
    const rawX = sumRows.map((r) => Number(r.allplay_win_pct));
    const rawY = sumRows.map((r) => Number(r.h2h_win_pct));
    const textPositions = _smartScatterTextPositions(rawX, rawY, xRange, yRange, compact);
    const h = compact ? 340 : 360;
    _reservePlotHeight(elId, h);
    global.Plotly.newPlot(elId, [{
      x: rawX,
      y: rawY,
      text: sumRows.map((r) => r.manager),
      customdata: sumRows.map((r) => Number(r.schedule_luck_wins)),
      hovertemplate: "<b>%{text}</b><br>All-Play: %{x:.1f}%<br>H2H: %{y:.1f}%<br>Luck: %{customdata:+.2f} W<extra></extra>",
      mode: "markers+text",
      textposition: textPositions,
      textfont: { size: 11, color: "#E2E8F0" },
      cliponaxis: true,
      marker: {
        size: 11,
        color: sumRows.map((r) => Number(r.schedule_luck_wins)),
        colorscale: [[0, "#F43F5E"], [0.5, "#94A3B8"], [1, "#10B981"]],
        cmid: 0,
        showscale: true,
        colorbar: { title: "Luck W", thickness: compact ? 8 : 12 },
      },
    }], makeLayout({
      title: { text: compact ? "Luck: H2H vs All-Play %" : "Schedule Luck: Actual H2H Win% vs All-Play Win%", font: { size: compact ? 12.5 : 13.5, color: "#F1F5F9" }, x: 0.02, y: 0.96, yref: "container", yanchor: "top" },
      xaxis: { type: "linear", title: "Round-Robin All-Play Win %", range: xRange },
      yaxis: { type: "linear", title: "Actual H2H Win %", range: yRange },
      height: h,
      margin: compact ? { t: 42, b: 54, l: 46, r: 10 } : { t: 46, b: 54, l: 58, r: 18 },
      shapes: [{ type: "line", x0: 0, y0: 0, x1: 100, y1: 100, line: { color: "#64748B", dash: "dash", width: 1 } }],
    }), PLOTLY_CFG);
  }

  function plotHistoryHeatmap(elId, matrix) {
    if (!global.Plotly || !matrix || !matrix.managers || !matrix.managers.length) return;
    const compact = isCompactPlot(elId);
    const textVals = (matrix.values || []).map((row) =>
      row.map((v) => (v === null || v === undefined ? "—" : `${Number(v).toFixed(0)}%`))
    );
    const h = compact ? 380 : 430;
    _reservePlotHeight(elId, h);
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
      title: { text: compact ? "Pairwise Round-Robin Win%" : "Pairwise Round-Robin Win% (Row Manager vs Column Manager)", font: { size: compact ? 12.5 : 13.5, color: "#F1F5F9" }, x: 0.02, y: 0.96, yref: "container", yanchor: "top" },
      xaxis: { type: "category", side: "bottom", automargin: true },
      yaxis: { type: "category", autorange: "reversed", automargin: true },
      height: h,
      margin: compact ? { t: 42, b: 64, l: 16, r: 10 } : { t: 46, b: 64, l: 20, r: 20 },
    }), PLOTLY_CFG);
  }

  function plotDraftQuadrant(elId, picks) {
    if (!global.Plotly || !picks || !picks.length) return;
    const compact = isCompactPlot(elId);
    const rows = picks.filter((r) => r.healthy_surplus_wk !== null && r.healthy_surplus_wk !== undefined);
    const verdictOrder = [
      "League-Winner",
      "Steal",
      "Fair Value",
      "Injured (Elite When Healthy)",
      "Injured / Missed Time",
      "Healthy Slumper",
      "Performance Bust",
    ];
    const present = [...new Set(rows.map((r) => r.verdict))];
    const verdicts = [
      ...verdictOrder.filter((v) => present.includes(v)),
      ...present.filter((v) => !verdictOrder.includes(v)),
    ];
    const palette = {
      "League-Winner": "#10B981",
      "Steal": "#34D399",
      "Fair Value": "#94A3B8",
      "Injured (Elite When Healthy)": "#38BDF8",
      "Injured / Missed Time": "#818CF8",
      "Healthy Slumper": "#F59E0B",
      "Performance Bust": "#FB7185",
    };
    const traces = verdicts.map((v) => {
      const sub = rows.filter((r) => r.verdict === v);
      return {
        x: sub.map((r) => Number(r.availability_pct)),
        y: sub.map((r) => Number(r.healthy_surplus_wk)),
        text: sub.map((r) => `${r.player_name} (#${r.pick_no}) — ${r.drafted_by}`),
        name: v,
        mode: "markers",
        marker: { size: 9, color: palette[v] || "#38BDF8", opacity: 0.90 },
      };
    });
    const h = compact ? 420 : 400;
    _reservePlotHeight(elId, h);
    global.Plotly.newPlot(elId, traces, makeLayout({
      title: { text: compact ? "Availability vs Surplus/wk" : "Injury vs Talent Quadrant (Availability vs Healthy Surplus/wk)", font: { size: compact ? 12.5 : 13.5, color: "#F1F5F9" }, x: 0.02, y: 0.96, yref: "container", yanchor: "top" },
      xaxis: { type: "linear", title: "Availability (% Weeks Played)" },
      yaxis: { type: "linear", title: "Healthy Surplus (FPTS/wk)" },
      height: h,
      margin: compact ? { t: 42, b: 122, l: 48, r: 10 } : { t: 46, b: 96, l: 58, r: 18 },
      legend: { orientation: "h", y: compact ? -0.28 : -0.24, yanchor: "top", x: 0.5, xanchor: "center", font: { size: 10.5 } },
      shapes: [
        { type: "line", x0: 60, x1: 60, y0: 0, y1: 1, yref: "paper", line: { color: "#64748B", dash: "dash", width: 1 } },
        { type: "line", x0: 0, x1: 1, xref: "paper", y0: 0, y1: 0, line: { color: "#64748B", dash: "dash", width: 1 } },
      ],
    }), PLOTLY_CFG);
    _attachChartToolbar(elId);
  }

  function plotDraftCurve(elId, picks, lensMode, xAxisMode) {
    if (!global.Plotly || !picks || !picks.length) return;
    const compact = isCompactPlot(elId);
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
      showlegend: false,
      marker: {
        size: 8.5,
        color: pts.map((r) => Number(r[cCol]) || 0),
        colorscale: [[0, "#F43F5E"], [0.5, "#CBD5E1"], [1, "#10B981"]],
        cmid: 0,
        showscale: true,
        colorbar: { title: "Surplus", thickness: compact ? 8 : 12 },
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
    const h = compact ? 420 : 400;
    _reservePlotHeight(elId, h);
    global.Plotly.newPlot(elId, traces, makeLayout({
      title: { text: `${yLbl} vs ${xLbl}`, font: { size: compact ? 12.5 : 13.5, color: "#F1F5F9" }, x: 0.02, y: 0.96, yref: "container", yanchor: "top" },
      xaxis: { type: "linear", title: xLbl },
      yaxis: { type: "linear", title: yLbl },
      height: h,
      margin: compact ? { t: 42, b: 104, l: 48, r: 10 } : { t: 46, b: 78, l: 58, r: 18 },
      legend: { orientation: "h", y: compact ? -0.26 : -0.22, yanchor: "top", x: 0.5, xanchor: "center", font: { size: 11 } },
    }), PLOTLY_CFG);
    _attachChartToolbar(elId);
  }

  function plotFeatureImportance(elId, featImp, opts = {}) {
    if (!global.Plotly || !featImp || !featImp.length) return;
    const compact = isCompactPlot(elId);
    const sorted = [...featImp].sort((a, b) => Number(a.ridge_abs_beta) - Number(b.ridge_abs_beta));
    const labelsMap = {
      season_avg_fpts: "Season Avg FPTS",
      star_hinge_24: "Star Upside Hinge (24+)",
      ewma_5g_fpts: "FPTS EWMA (5g)",
      ewma_10g_fpts: "FPTS EWMA (10g)",
      rolling_std_10g: "FPTS Volatility SD (10g)",
      regressed_fpm: "Regressed FPTS/Min",
      games_last_7d: "Games Last 7 Days",
      team_spread: "Team Point Spread",
      same_pos_min_vacuum: "Same-Pos Min Vacuum",
      team_min_vacuum: "Team Min Vacuum",
      teammate_fpts_vacuum: "Teammate FPTS Vacuum",
      opp_def_mult: "Opp Defense Mult",
      opp_def_x_base: "Opp Def × Player Base",
      opp_dvp_mult: "Opp Pos Defense (DvP)",
      opp_rim_protector_out: "Opp Rim Protector Out",
      minutes_trend: "Minutes Trend (3g vs 10g)",
      minutes_ewma_3g: "Minutes EWMA (3g)",
      minutes_ewma_10g: "Minutes EWMA (10g)",
      minutes_season_avg: "Minutes Season Avg",
      starter_rate_5g: "Starter Rate (5g)",
      fpm_ewma_5g: "FPTS/Min Surge (5g)",
      usage_rate_ewma_5g: "Usage Rate (5g)",
      is_b2b: "Back-to-Back (Rest ≤1d)",
      team_days_rest: "Team Days Rest",
      is_injury_return: "Injury Return Ramp",
      player_games_missed_prior: "Games Missed Prior",
      games_played_prior: "Season Games Played",
      implied_team_total: "Implied Team Total",
      vegas_total: "Vegas Game Total",
      abs_spread: "Blowout Risk (|Spread|)",
      opp_pace_ewma: "Opponent Pace",
      team_pace_ewma: "Team Pace",
      is_home: "Home Court",
      player_age: "Player Age",
      years_exp: "NBA Experience (Yrs)",
      age_x_b2b: "Age × Back-to-Back",
      player_height_in: "Height (in)",
      player_bmi: "BMI (Body Frame)",
      fpts_cv_10g: "FPTS Volatility CV (10g)",
      three_pt_rate_10g: "3PT Make Rate (10g)",
      stocks_pm_10g: "Stocks/Min (10g)",
    };
    const _humanFeat = (k) => labelsMap[k] || String(k || "")
      .replace(/_/g, " ")
      .replace(/\bfpts\b/gi, "FPTS")
      .replace(/\bewma\b/gi, "EWMA")
      .replace(/\bstd\b/gi, "SD")
      .replace(/\bavg\b/gi, "Avg")
      .replace(/\bdvp\b/gi, "DvP")
      .replace(/\b([a-z])/g, (m) => m.toUpperCase());
    const title = opts.title || "Stage 2 · Context FPTS Drivers (per 1-SD shift)";
    const xTitle = opts.xTitle || "|Beta| (FPTS per 1-SD shift)";
    const unit = opts.unit || "FPTS";
    const colors = sorted.map((r) => (Number(r.ridge_beta ?? 1) >= 0 ? "#34D399" : "#FB7185"));
    const hoverTxt = sorted.map((r) => {
      const b = Number(r.ridge_beta ?? r.ridge_abs_beta);
      const sgn = b >= 0 ? "+" : "";
      const nm = _humanFeat(r.feature);
      return `<b>${nm}</b> (${r.feature})<br>Effect per +1 SD: <b>${sgn}${b.toFixed(2)} ${unit}</b>`;
    });
    const h = opts.height || 360;
    _reservePlotHeight(elId, h);
    global.Plotly.newPlot(elId, [{
      x: sorted.map((r) => Number(r.ridge_abs_beta)),
      y: sorted.map((r) => _humanFeat(r.feature)),
      type: "bar",
      orientation: "h",
      marker: { color: colors },
      customdata: hoverTxt,
      hovertemplate: "%{customdata}<extra></extra>",
    }], makeLayout({
      title: { text: title, font: { size: compact ? 12.5 : 13.5, color: "#F1F5F9" }, x: 0.02, y: 0.96, yref: "container", yanchor: "top" },
      xaxis: { type: "linear", title: xTitle },
      yaxis: { type: "category", automargin: true },
      height: h,
      margin: compact ? { t: 42, b: 44, l: 12, r: 10 } : { t: 46, b: 42, l: 16, r: 18 },
    }), PLOTLY_CFG);
  }

  function plotMultiTeamDist(elId, teamsList) {
    if (!global.Plotly || !Array.isArray(teamsList) || teamsList.length === 0) return;
    const compact = isCompactPlot(elId);
    const palette = [
      "#38BDF8", "#F97316", "#31CF8E", "#60A5FA", "#FB7185",
      "#FBBF24", "#2DD4BF", "#06B6D4", "#34D399", "#F59E0B",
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
    const titleStr = compact
      ? (teamsList.length === 2
        ? `${teamsList[0].display_name} vs ${teamsList[1].display_name}`
        : `Multi-Team Comparison (${teamsList.length})`)
      : (teamsList.length === 2
        ? `${teamsList[0].display_name} vs ${teamsList[1].display_name} — Correlated Density Curves`
        : `Multi-Team Comparison (${teamsList.length} Teams) — Correlated Density Curves`);
    const h = compact ? 385 : 350;
    _reservePlotHeight(elId, h);
    global.Plotly.newPlot(elId, traces, makeLayout({
      title: { text: titleStr, font: { size: compact ? 12.5 : 14, color: "#F1F5F9" }, x: 0.02, y: 0.96, yref: "container", yanchor: "top" },
      xaxis: { type: "linear", title: compact ? "Weekly FPTS" : "Projected Weekly Fantasy Points" },
      yaxis: { type: "linear", title: compact ? "Density (%)" : "Probability Density (%)" },
      shapes,
      height: h,
      margin: compact ? { t: 42, b: 108, l: 42, r: 10 } : { t: 46, b: 84, l: 54, r: 18 },
      legend: { orientation: "h", y: compact ? -0.26 : -0.22, yanchor: "top", x: 0.5, xanchor: "center", font: { size: 11 } },
    }), PLOTLY_CFG);
  }

  function _renderTrajectorySvg(el, traj) {
    const pts = traj.points;
    const W = 900, H = 310, ml = 48, mr = 54, mt = 36, mb = 36;
    const pw = W - ml - mr, ph = H - mt - mb;
    const n = pts.length;
    const sx = (i) => ml + (n <= 1 ? pw / 2 : (i / (n - 1)) * pw);
    const sy = (pct) => mt + ph - (Math.max(0, Math.min(100, pct)) / 100) * ph;
    const maxSd = Math.max(5, ...pts.map((p) => Number(p.remaining_sd || 0))) * 1.15;
    const sySd = (sd) => mt + ph - (Math.max(0, sd) / maxSd) * ph;

    let topFutIdx = -1, topFutSwing = 0;
    pts.forEach((p, idx) => {
      if (p.phase === "future" && p.highlight && p.highlight.win_pct_swing > topFutSwing) {
        topFutSwing = p.highlight.win_pct_swing;
        topFutIdx = idx;
      }
    });

    const p10Poly = [
      ...pts.map((p, i) => `${sx(i).toFixed(1)},${sy(Number(p.win_prob_p90 ?? p.win_prob) * 100).toFixed(1)}`),
      ...[...pts].reverse().map((p, i) => `${sx(n - 1 - i).toFixed(1)},${sy(Number(p.win_prob_p10 ?? p.win_prob) * 100).toFixed(1)}`),
    ].join(" ");
    const p25Poly = [
      ...pts.map((p, i) => `${sx(i).toFixed(1)},${sy(Number(p.win_prob_p75 ?? p.win_prob) * 100).toFixed(1)}`),
      ...[...pts].reverse().map((p, i) => `${sx(n - 1 - i).toFixed(1)},${sy(Number(p.win_prob_p25 ?? p.win_prob) * 100).toFixed(1)}`),
    ].join(" ");
    const linePts = pts.map((p, i) => `${sx(i).toFixed(1)},${sy(Number(p.win_prob) * 100).toFixed(1)}`).join(" ");

    const barW = Math.max(14, Math.min(34, (pw / Math.max(1, n)) * 0.45));
    const bars = pts.map((p, i) => {
      const sd = Number(p.remaining_sd || 0);
      const yTop = sySd(sd);
      const bh = Math.max(0, mt + ph - yTop);
      return `<rect x="${(sx(i) - barW / 2).toFixed(1)}" y="${yTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" fill="rgba(148,163,184,0.22)" stroke="rgba(148,163,184,0.45)" rx="2" />`;
    }).join("");

    const nowIdx = pts.findIndex((p) => p.phase === "now");
    const nowLine = nowIdx >= 0
      ? `<line x1="${sx(nowIdx).toFixed(1)}" y1="${mt}" x2="${sx(nowIdx).toFixed(1)}" y2="${mt + ph}" stroke="rgba(244,247,250,0.4)" stroke-width="1.5" stroke-dasharray="5,4" />`
      : "";

    const dots = pts.map((p, i) => {
      const cx = sx(i), cy = sy(Number(p.win_prob) * 100);
      let col = "#38BDF8", r = 4.5;
      if (p.phase === "now") { col = "#F8FAFC"; r = 5.5; }
      else if (p.highlight && p.highlight.is_past) { col = p.highlight.win_pct_delta >= 0 ? "#31CF8E" : "#FB7185"; r = 6; }
      else if (p.highlight && i === topFutIdx) { col = "#F59E0B"; r = 6; }
      let ann = "";
      if (p.highlight && (p.phase !== "future" || i === topFutIdx)) {
        const h = p.highlight;
        const sNm = shortPlayerSurname(h.player_name);
        const txt = h.is_past
          ? `${sNm} ${h.actual} (${h.win_pct_delta >= 0 ? "+" : ""}${h.win_pct_delta.toFixed(1)}%)`
          : `Peak: ${sNm} (±${h.win_pct_swing.toFixed(1)}%)`;
        const ty = cy > mt + ph * 0.6 ? cy - 14 : cy + 18;
        ann = `<text x="${cx.toFixed(1)}" y="${ty.toFixed(1)}" text-anchor="middle" fill="#F4F7FA" font-size="11" font-weight="600">${txt}</text>`;
      }
      return `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${col}" stroke="#0D141C" stroke-width="1.5"><title>${p.label}: ${(Number(p.win_prob) * 100).toFixed(1)}% Win% | ±${Number(p.remaining_sd || 0).toFixed(1)} SD</title></circle>${ann}`;
    }).join("");

    const xLbls = pts.map((p, i) => `<text x="${sx(i).toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="#94A3B8" font-size="11">${p.label}</text>`).join("");
    const yLbls = [0, 25, 50, 75, 100].map((v) => {
      const yy = sy(v);
      return `<line x1="${ml}" y1="${yy.toFixed(1)}" x2="${W - mr}" y2="${yy.toFixed(1)}" stroke="rgba(148,163,184,${v === 50 ? 0.32 : 0.09})" ${v === 50 ? 'stroke-dasharray="4,4"' : ""} /><text x="${ml - 8}" y="${(yy + 3).toFixed(1)}" text-anchor="end" fill="#94A3B8" font-size="11">${v}%</text>`;
    }).join("");

    el.innerHTML = `
      <div style="width:100%;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
          <b style="font-size:13.5px;color:#F1F5F9;">${traj.team_a} vs ${traj.team_b} — Weekly Win% Trajectory &amp; Variability Decay</b>
          <div style="display:flex;gap:12px;font-size:11px;color:#CBD5E1;">
            <span><span style="color:#38BDF8;">●</span> Win%</span>
            <span><span style="color:rgba(56,189,248,0.6);">■</span> P10–90 / P25–75</span>
            <span><span style="color:#94A3B8;">■</span> Remaining ±SD</span>
          </div>
        </div>
        <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;background:rgba(13,20,28,0.68);border-radius:8px;">
          ${yLbls}
          <polygon points="${p10Poly}" fill="rgba(56,189,248,0.09)" />
          <polygon points="${p25Poly}" fill="rgba(56,189,248,0.22)" />
          ${bars}
          ${nowLine}
          <polyline points="${linePts}" fill="none" stroke="#38BDF8" stroke-width="2.8" />
          ${dots}
          ${xLbls}
        </svg>
      </div>`;
  }

  function shortPlayerSurname(name) {
    const parts = String(name || "").trim().split(/\s+/).filter(Boolean);
    if (!parts.length) return "";
    if (parts.length === 1) return parts[0];
    const last = parts[parts.length - 1];
    if (/^(jr\.?|sr\.?|ii|iii|iv|v)$/i.test(last) && parts.length >= 2) {
      return `${parts[parts.length - 2]} ${last}`;
    }
    return last;
  }

  function plotWinTrajectory(elId, traj) {
    const el = document.getElementById(elId);
    if (!el || !traj || !Array.isArray(traj.points) || !traj.points.length) return;
    if (!global.Plotly) {
      _renderTrajectorySvg(el, traj);
      return;
    }
    const compact = isCompactPlot(el);
    const pts = traj.points;
    const x = pts.map((p) => p.label);
    const wp = pts.map((p) => Number(p.win_prob || 0) * 100);
    const p10 = pts.map((p) => Number(p.win_prob_p10 ?? p.win_prob ?? 0) * 100);
    const p25 = pts.map((p) => Number(p.win_prob_p25 ?? p.win_prob ?? 0) * 100);
    const p75 = pts.map((p) => Number(p.win_prob_p75 ?? p.win_prob ?? 0) * 100);
    const p90 = pts.map((p) => Number(p.win_prob_p90 ?? p.win_prob ?? 0) * 100);
    const remSd = pts.map((p) => Number(p.remaining_sd ?? 0));
    const projA = pts.map((p) => (p.proj_a != null ? Number(p.proj_a) : null));
    const projB = pts.map((p) => (p.proj_b != null ? Number(p.proj_b) : null));
    const hasProj = projA.some((v) => v != null);

    const hoverText = pts.map((p) => {
      const lines = [
        `<b>${p.label}</b> (${p.phase === "past" ? "Resolved" : (p.phase === "future" ? "Projected" : p.phase.toUpperCase())})`,
        `Win%: <b>${(Number(p.win_prob || 0) * 100).toFixed(1)}%</b>` + (p.phase === "past" ? ` (Day Δ: ${p.day_delta_pct >= 0 ? "+" : ""}${p.day_delta_pct}%)` : ""),
      ];
      if (p.proj_a != null && p.proj_b != null) {
        const mSgn = Number(p.proj_margin || 0) >= 0 ? "+" : "";
        lines.push(`Proj Score: <b>${Number(p.proj_a).toFixed(1)}</b> vs <b>${Number(p.proj_b).toFixed(1)}</b> (${mSgn}${Number(p.proj_margin || 0).toFixed(1)})`);
      }
      lines.push(`Remaining Variability: <b>±${Number(p.remaining_sd || 0).toFixed(1)} pts</b>`);
      if (Array.isArray(p.contributors) && p.contributors.length) {
        lines.push("<br><b>Top Player Impacts:</b>");
        p.contributors.slice(0, 4).forEach((c) => {
          if (c.is_past) {
            const sgn = c.win_pct_delta >= 0 ? "+" : "";
            lines.push(`• ${c.player_name} (${c.side}): ${c.actual} pts → <b>${sgn}${c.win_pct_delta.toFixed(1)}%</b>`);
          } else {
            lines.push(`• ${c.player_name} (${c.side}): proj ${c.proj} (±${c.win_pct_swing.toFixed(1)}% swing)`);
          }
        });
      }
      return lines.join("<br>");
    });

    const traces = [
      {
        x, y: p90, type: "scatter", mode: "lines", line: { width: 0 },
        showlegend: false, hoverinfo: "skip",
      },
      {
        x, y: p10, type: "scatter", mode: "lines", fill: "tonexty",
        fillcolor: "rgba(56, 189, 248, 0.09)", line: { width: 0 },
        name: compact ? "P10–P90" : "P10–P90 Win% Band", hoverinfo: "skip",
      },
      {
        x, y: p75, type: "scatter", mode: "lines", line: { width: 0 },
        showlegend: false, hoverinfo: "skip",
      },
      {
        x, y: p25, type: "scatter", mode: "lines", fill: "tonexty",
        fillcolor: "rgba(56, 189, 248, 0.22)", line: { width: 0 },
        name: compact ? "P25–P75" : "P25–P75 Win% Band", hoverinfo: "skip",
      },
      {
        x, y: remSd, type: "bar", yaxis: "y2",
        name: compact ? "Rem ±SD" : "Remaining Variability (±SD pts)",
        marker: { color: "rgba(148, 163, 184, 0.22)", line: { color: "rgba(148, 163, 184, 0.45)", width: 1 } },
        hovertemplate: "%{x}<br>Remaining SD: ±%{y:.1f} pts<extra></extra>",
      },
      {
        x, y: wp, type: "scatter", mode: "lines+markers",
        name: `${traj.team_a} Win%`,
        line: { color: "#38BDF8", width: 3 },
        marker: {
          size: pts.map((p) => (p.highlight ? 11 : (p.phase === "now" ? 10 : 7))),
          color: pts.map((p) => {
            if (p.phase === "now") return "#F8FAFC";
            if (p.highlight && p.highlight.is_past) return p.highlight.win_pct_delta >= 0 ? "#31CF8E" : "#FB7185";
            if (p.highlight) return "#F59E0B";
            return "#38BDF8";
          }),
          line: { color: "#0D141C", width: 1.5 },
        },
        text: hoverText,
        hoverinfo: "text",
      },
    ];

    if (hasProj) {
      const hoverProjA = pts.map((p) => {
        const dA = Number(p.day_pts_a || 0);
        const dTxt = p.phase === "past" ? `<br>Day Shift: <b>${dA >= 0 ? "+" : ""}${dA.toFixed(1)} pts</b>` : "";
        return `<b>${p.label}</b><br>${traj.team_a} Proj: <b>${Number(p.proj_a || 0).toFixed(1)}</b>${dTxt}`;
      });
      const hoverProjB = pts.map((p) => {
        const dB = Number(p.day_pts_b || 0);
        const dTxt = p.phase === "past" ? `<br>Day Shift: <b>${dB >= 0 ? "+" : ""}${dB.toFixed(1)} pts</b>` : "";
        return `<b>${p.label}</b><br>${traj.team_b} Proj: <b>${Number(p.proj_b || 0).toFixed(1)}</b>${dTxt}`;
      });
      traces.push(
        {
          x, y: projA, yaxis: "y3", type: "scatter", mode: "lines+markers",
          name: `${traj.team_a} Proj`,
          line: { color: "#31CF8E", width: 2.5 },
          marker: { size: 6, color: "#31CF8E", line: { color: "#0D141C", width: 1 } },
          text: hoverProjA,
          hoverinfo: "text",
        },
        {
          x, y: projB, yaxis: "y3", type: "scatter", mode: "lines+markers",
          name: `${traj.team_b} Proj`,
          line: { color: "#FB7185", width: 2.2, dash: "dot", shape: "spline", smoothing: 0.72 },
          marker: { size: 5.5, color: "#FB7185", line: { color: "#0D141C", width: 1 } },
          text: hoverProjB,
          hoverinfo: "text",
        }
      );
    }

    const annotations = [];
    // Find the single highest-swing future day and single biggest past shift
    let topFutIdx = -1;
    let topFutSwing = 0;
    let topPastIdx = -1;
    let topPastAbs = 0;
    pts.forEach((p, idx) => {
      if (p.phase === "future" && p.highlight && p.highlight.win_pct_swing > topFutSwing) {
        topFutSwing = p.highlight.win_pct_swing;
        topFutIdx = idx;
      }
      if (p.phase === "past" && p.highlight && Math.abs(p.highlight.win_pct_delta || 0) > topPastAbs) {
        topPastAbs = Math.abs(p.highlight.win_pct_delta || 0);
        topPastIdx = idx;
      }
    });
    pts.forEach((p, idx) => {
      if (!p.highlight) return;
      if (compact) {
        if (idx !== topPastIdx && idx !== topFutIdx) return;
      } else if (p.phase === "future" && idx !== topFutIdx) {
        return;
      }
      const h = p.highlight;
      const lastNm = shortPlayerSurname(h.player_name);
      const lbl = h.is_past
        ? (compact
          ? `${lastNm} ${h.win_pct_delta >= 0 ? "+" : ""}${h.win_pct_delta.toFixed(1)}%`
          : `${lastNm} ${h.actual} pts (${h.win_pct_delta >= 0 ? "+" : ""}${h.win_pct_delta.toFixed(1)}%)`)
        : (compact
          ? `Peak: ${lastNm} ±${h.win_pct_swing.toFixed(1)}%`
          : `Peak Swing: ${lastNm} (±${h.win_pct_swing.toFixed(1)}%)`);
      const bothHigh = compact && topPastIdx >= 0 && topFutIdx >= 0 && wp[topPastIdx] > 62 && wp[topFutIdx] > 62;
      const bothLow = compact && topPastIdx >= 0 && topFutIdx >= 0 && wp[topPastIdx] < 38 && wp[topFutIdx] < 38;
      let axVal = 0;
      let ayVal = wp[idx] > 65 ? 30 : -32;
      if (compact) {
        if (bothHigh) {
          ayVal = idx === topPastIdx ? 26 : 60;
          axVal = idx === topPastIdx ? -12 : 12;
        } else if (bothLow) {
          ayVal = idx === topPastIdx ? -24 : -58;
          axVal = idx === topPastIdx ? -12 : 12;
        } else {
          ayVal = wp[idx] > 62 ? 32 : (wp[idx] < 38 ? -28 : (idx === topPastIdx ? -28 : 32));
        }
      }
      annotations.push({
        x: p.label,
        y: wp[idx],
        yref: "y",
        text: lbl,
        showarrow: true,
        arrowhead: 2,
        arrowsize: 0.8,
        arrowcolor: h.is_past ? (h.win_pct_delta >= 0 ? "#31CF8E" : "#FB7185") : "#F59E0B",
        ax: axVal,
        ay: ayVal,
        font: { size: 11, color: "#F4F7FA" },
        bgcolor: "rgba(13, 20, 28, 0.90)",
        bordercolor: "rgba(148, 163, 184, 0.35)",
        borderwidth: 1,
        borderpad: 3,
      });
    });

    const shapes = [
      {
        type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 50, y1: 50,
        line: { color: "rgba(148, 163, 184, 0.35)", width: 1.2, dash: "dot" },
      },
    ];
    const nowIdx = pts.findIndex((p) => p.phase === "now");
    if (nowIdx >= 0) {
      shapes.push({
        type: "line", xref: "x", x0: pts[nowIdx].label, x1: pts[nowIdx].label,
        yref: "paper", y0: 0, y1: 1,
        line: { color: "rgba(244, 247, 250, 0.38)", width: 1.5, dash: "dash" },
      });
    }

    const h = compact ? (hasProj ? 560 : 440) : (hasProj ? 520 : 410);
    const layoutCfg = {
      title: {
        text: compact
          ? `${traj.team_a} vs ${traj.team_b} · Win%`
          : (hasProj
            ? `${traj.team_a} vs ${traj.team_b} — Weekly Win% & Projected Score Trajectory`
            : `${traj.team_a} vs ${traj.team_b} — Weekly Win% Trajectory & Variability Decay`),
        font: { size: compact ? 12 : 14, color: "#F4F7FA" },
        x: 0.02,
        y: 0.97,
        yref: "container",
        yanchor: "top",
      },
      xaxis: { type: "category", title: "", anchor: hasProj ? "y3" : "y", tickangle: compact ? -35 : 0 },
      yaxis: {
        type: "linear",
        title: compact ? "Win%" : "Win Probability (%)",
        range: [0, 104],
        ...(hasProj ? { domain: [0.40, 1.0] } : {}),
      },
      yaxis2: {
        title: compact ? "±SD" : "Remaining SD (±pts)",
        overlaying: "y",
        side: "right",
        rangemode: "tozero",
        showgrid: false,
        automargin: true,
        font: { color: "#94A3B8" },
      },
      shapes,
      annotations,
      height: h,
      margin: compact ? { t: 62, b: 148, l: 42, r: 42 } : { t: 54, b: 102, l: 58, r: 60 },
      legend: compact
        ? { orientation: "h", y: -0.34, yanchor: "top", x: 0.5, xanchor: "center", font: { size: 11 } }
        : { orientation: "h", y: -0.17, yanchor: "top", x: 0.5, xanchor: "center", font: { size: 11.5 } },
    };
    if (hasProj) {
      layoutCfg.yaxis3 = {
        type: "linear",
        title: compact ? "FPTS" : "Proj FPTS",
        domain: [0.0, 0.30],
        automargin: true,
      };
    }

    _reservePlotHeight(elId, h);
    global.Plotly.newPlot(elId, traces, makeLayout(layoutCfg), PLOTLY_CFG);
    _attachChartToolbar(elId);
  }


  function _escapeSvgText(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function _shortGameDay(dateStr, lbl) {
    if (dateStr && /^\d{4}-\d{2}-\d{2}/.test(String(dateStr))) {
      const parts = String(dateStr).slice(0, 10).split("-").map(Number);
      const dt = new Date(Date.UTC(parts[0], parts[1] - 1, parts[2]));
      const names = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
      return names[dt.getUTCDay()];
    }
    const m = String(lbl || "").match(/^(\d{2}\/\d{2})/);
    return m ? m[1] : String(lbl || "").slice(0, 5);
  }

  function _shortGameOpp(lbl) {
    const s = String(lbl || "").replace(/\s*\[Cup\]/i, "").trim();
    const m = s.match(/(?:vs|@)\s+([A-Z]{2,4})/i);
    if (!m) return s.slice(0, 7);
    const sep = /@/i.test(s) ? "@" : "vs";
    return `${sep} ${m[1].toUpperCase()}`;
  }

  function buildStaircaseSvg(row, activePlayedIdx = 0, todayDate = "") {
    if (!row) return "";
    const played = Array.isArray(row.played_games) ? row.played_games : [];
    const rem = Array.isArray(row.rem_games_detail) ? row.rem_games_detail : [];
    const evCut = row.ev_cutoff != null && Number.isFinite(Number(row.ev_cutoff)) ? Number(row.ev_cutoff) : null;
    const winCut = row.win_opt_cutoff != null && Number.isFinite(Number(row.win_opt_cutoff)) ? Number(row.win_opt_cutoff) : evCut;
    const status = String(row.status || "").toUpperCase();

    const games = [];
    played.forEach((pg, idx) => {
      const isLastPlayed = idx === played.length - 1;
      let cut = null;
      if (rem.length > 0) {
        if (isLastPlayed && status === "PLAYED_OPEN") {
          cut = winCut != null ? winCut : evCut;
        } else if (evCut != null) {
          cut = evCut;
        } else if (rem[0] && rem[0].ev_cutoff != null) {
          cut = Number(rem[0].ev_cutoff);
        }
      }
      games.push({
        kind: "played",
        playedIdx: idx,
        lbl: _shortGameDay(pg.date, pg.label),
        opp: _shortGameOpp(pg.label),
        score: Number(pg.fpts ?? 0),
        proj: null,
        cut,
        isTonight: false,
      });
    });

    rem.forEach((rg, idx) => {
      const cutRaw = rg.ev_cutoff != null && Number.isFinite(Number(rg.ev_cutoff)) ? Number(rg.ev_cutoff) : null;
      games.push({
        kind: "rem",
        playedIdx: -1,
        lbl: _shortGameDay(rg.date, rg.label),
        opp: _shortGameOpp(rg.label),
        score: null,
        proj: Number(rg.mu ?? 0),
        cut: idx === rem.length - 1 ? null : cutRaw,
        isTonight: Boolean(todayDate && rg.date && String(rg.date).slice(0, 10) === String(todayDate).slice(0, 10)),
      });
    });

    if (!games.length) {
      return "";
    }

    // Ensure non-null cutoff sequence is non-increasing across chronological games
    let prevNonNull = null;
    for (let i = games.length - 1; i >= 0; i--) {
      if (games[i].cut != null) {
        if (prevNonNull != null && games[i].cut < prevNonNull) {
          games[i].cut = prevNonNull;
        }
        prevNonNull = games[i].cut;
      }
    }

    const n = games.length;
    const W = 340, H = 140, pL = 10, pR = 10, pT = 24, pB = 34;
    const plotW = W - pL - pR;
    const plotH = H - pT - pB;
    const colW = plotW / n;
    const vals = games.map((g) => (g.score != null ? g.score : g.proj));
    const cuts = games.map((g) => g.cut).filter((c) => c != null && Number.isFinite(c));
    const maxVal = Math.max(...vals, ...cuts, 12) * 1.22;
    const yOf = (v) => pT + plotH - (Math.max(0, v) / maxVal) * plotH;
    const baseLineY = pT + plotH;

    let stepPath = "";
    const stepLabels = [];
    let hasAnyCut = false;
    games.forEach((g, i) => {
      const x0 = pL + i * colW;
      const x1 = x0 + colW;
      const isFinal = g.cut == null;
      if (!isFinal) hasAnyCut = true;
      const yStep = isFinal ? (baseLineY - plotH * 0.20) : yOf(g.cut);
      const barV = g.score != null ? g.score : g.proj;
      const byBar = yOf(barV);
      if (i === 0) stepPath += `M ${x0.toFixed(1)} ${yStep.toFixed(1)} L ${x1.toFixed(1)} ${yStep.toFixed(1)}`;
      else stepPath += ` L ${x0.toFixed(1)} ${yStep.toFixed(1)} L ${x1.toFixed(1)} ${yStep.toFixed(1)}`;
      const barNearStep = !isFinal && byBar <= yStep + 4 && byBar >= yStep - 14;
      const lblY = barNearStep ? Math.max(12, Math.min(yStep, byBar) - 6) : Math.max(12, yStep - 6);
      stepLabels.push({
        cx: x0 + colW / 2,
        y: lblY,
        txt: isFinal ? "FINAL" : g.cut.toFixed(1),
      });
    });

    const barWidth = Math.min(46, colW * 0.56);
    const barsHtml = games.map((g, i) => {
      const isDone = g.kind === "played";
      const isPicked = isDone && g.playedIdx === activePlayedIdx;
      const v = g.score != null ? g.score : g.proj;
      const cx = pL + i * colW + colW / 2;
      const bx = cx - barWidth / 2;
      const by = yOf(v);
      const bh = Math.max(8, baseLineY - by);
      const beatCut = isDone && (g.cut == null || v >= g.cut);
      const fill = isDone
        ? (beatCut ? "#31CF8E" : "#F59E0B")
        : (g.isTonight ? "#38BDF8" : "#223042");
      const stroke = isPicked ? "#F4F7FA" : "none";
      const cls = isDone ? "ck-stair-hit" : "";
      const dataAttr = isDone ? `data-pick-game="${g.playedIdx}" role="button" tabindex="0" aria-label="Select ${_escapeSvgText(g.lbl)} ${_escapeSvgText(g.opp)} ${v.toFixed(1)} points"` : "";
      // Place bar score cleanly inside tall bars to eliminate collisions with bare cutoff numbers above steps
      const isFinalStep = g.cut == null;
      const yStep = isFinalStep ? (baseLineY - plotH * 0.20) : yOf(g.cut);
      const insideBar = bh >= 24;
      let scoreY = insideBar ? (by + 14) : (Math.abs(by - yStep) < 15 ? baseLineY - 5 : by - 5);
      if (insideBar && !isFinalStep && Math.abs(scoreY - yStep) < 12) {
        scoreY = Math.min(baseLineY - 5, Math.max(by + 14, yStep + 14));
      }
      const scoreFill = insideBar
        ? (isDone ? "#07130E" : "#E6EEF7")
        : "#C5D2E0";
      return `
        <g class="${cls}" ${dataAttr}>
          <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barWidth.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${fill}" fill-opacity="${isDone ? "0.94" : "0.88"}" stroke="${stroke}" stroke-width="${isPicked ? "1.8" : "0"}" />
          <text x="${cx.toFixed(1)}" y="${scoreY.toFixed(1)}" text-anchor="middle" fill="${scoreFill}" font-size="10.5" font-weight="800" class="mono">${v.toFixed(g.score != null ? 1 : 0)}</text>
          <text x="${cx.toFixed(1)}" y="${(baseLineY + 13).toFixed(1)}" text-anchor="middle" fill="${isPicked ? "#38BDF8" : "#C5D2E0"}" font-size="10.5" font-weight="${isPicked ? "800" : "600"}">${_escapeSvgText(g.lbl)}${isPicked ? " ·" : ""}</text>
          <text x="${cx.toFixed(1)}" y="${(baseLineY + 25).toFixed(1)}" text-anchor="middle" fill="#8FA3B8" font-size="9.5">${_escapeSvgText(g.opp)}</text>
        </g>`;
    }).join("");

    const cutOverlay = (hasAnyCut || n > 0)
      ? `<path d="${stepPath}" fill="none" stroke="#F59E0B" stroke-width="2.2" stroke-linejoin="miter" />
         ${stepLabels.map((sl) => `
           <text x="${sl.cx.toFixed(1)}" y="${sl.y.toFixed(1)}" text-anchor="middle" fill="${sl.txt === "FINAL" ? "#F4F7FA" : "#FDE68A"}" stroke="#0D141C" stroke-width="3.5" paint-order="stroke" stroke-linejoin="round" font-size="11" font-weight="800" class="mono">${_escapeSvgText(sl.txt)}</text>
         `).join("")}`
      : "";

    return `
      <svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block;" role="img" aria-label="Game scores against descending DP lock cutoff staircase">
        <line x1="${pL}" x2="${W - pR}" y1="${baseLineY}" y2="${baseLineY}" stroke="#253445" stroke-width="1" />
        ${barsHtml}
        ${cutOverlay}
      </svg>`;
  }

  function _smoothSvgPath(coords) {
    if (!coords || !coords.length) return "";
    if (coords.length === 1) return `M ${coords[0][0].toFixed(1)} ${coords[0][1].toFixed(1)}`;
    let d = `M ${coords[0][0].toFixed(1)} ${coords[0][1].toFixed(1)}`;
    for (let i = 0; i < coords.length - 1; i++) {
      const p0 = coords[i];
      const p1 = coords[i + 1];
      const cx = (p0[0] + p1[0]) / 2;
      d += ` C ${cx.toFixed(1)} ${p0[1].toFixed(1)}, ${cx.toFixed(1)} ${p1[1].toFixed(1)}, ${p1[0].toFixed(1)} ${p1[1].toFixed(1)}`;
    }
    return d;
  }

  let _ckSvgUid = 0;
  function renderCompactTrajectorySvg(container, data, isSimMode = false) {
    const el = typeof container === "string" ? document.querySelector(container) : container;
    if (!el) return;
    const pts = (data && data.win_trajectory && Array.isArray(data.win_trajectory.points))
      ? data.win_trajectory.points
      : [];
    if (pts.length < 2) {
      el.innerHTML = `<div class="muted" style="font-size:11.5px;padding:18px 6px;text-align:center;">Weekly trajectory unavailable for this matchup.</div>`;
      return;
    }
    const uid = ++_ckSvgUid;
    const W = 360, H = 148, pL = 34, pR = 14, pT = 18, pB = 22;
    const xOf = (i) => pL + (i / (pts.length - 1)) * (W - pL - pR);
    const wpPct = (p) => Math.max(0, Math.min(100, Number(p.win_prob ?? 0.5) * 100));
    const loPct = (p) => Math.max(0, Math.min(100, Number(p.win_prob_p10 ?? p.win_prob ?? 0.5) * 100));
    const hiPct = (p) => Math.max(0, Math.min(100, Number(p.win_prob_p90 ?? p.win_prob ?? 0.5) * 100));

    const allVals = pts.flatMap((p) => [wpPct(p), loPct(p), hiPct(p)]);
    const minRaw = Math.min(...allVals);
    const maxRaw = Math.max(...allVals);
    const yMin = minRaw >= 48 ? 45 : (minRaw >= 20 ? 15 : 0);
    const yMax = maxRaw <= 52 ? 55 : 100;
    const yOf = (v) => pT + (1 - (Math.max(yMin, Math.min(yMax, v)) - yMin) / Math.max(10, yMax - yMin)) * (H - pT - pB);

    const lineCoords = pts.map((p, i) => [xOf(i), yOf(wpPct(p))]);
    const smoothLine = _smoothSvgPath(lineCoords);
    const upperCoords = pts.map((p, i) => [xOf(i), yOf(hiPct(p))]);
    const lowerCoords = [...pts].reverse().map((p, j) => {
      const i = pts.length - 1 - j;
      return [xOf(i), yOf(loPct(p))];
    });
    const bandPath = `${_smoothSvgPath(upperCoords)} L ${lowerCoords[0][0].toFixed(1)},${lowerCoords[0][1].toFixed(1)} ${_smoothSvgPath(lowerCoords).replace(/^M [^ ]+ [^ ]+/, "")} Z`;
    const areaPath = `${smoothLine} L ${xOf(pts.length - 1).toFixed(1)},${(H - pB).toFixed(1)} L ${xOf(0).toFixed(1)},${(H - pB).toFixed(1)} Z`;

    const nowIdx = Math.max(0, pts.findIndex((p) => p.phase === "now"));
    const col = isSimMode ? "#3B82F6" : "#31CF8E";
    const bandFill = isSimMode ? "rgba(59,130,246,0.16)" : "rgba(56,189,248,0.13)";
    const gridVals = [yMin, Math.round((yMin + yMax) / 2), yMax];
    if (yMin < 50 && yMax > 50 && !gridVals.includes(50)) gridVals.push(50);
    const labelStep = pts.length > 7 ? 2 : 1;
    const nowX = xOf(nowIdx);
    const nowWp = wpPct(pts[nowIdx]);
    const tagX = nowX + 76 > W - pR ? nowX - 78 : nowX + 6;
    const colW = (W - pL - pR) / Math.max(1, pts.length - 1);

    const fmtReadout = (idx) => {
      const p = pts[idx];
      const lbl = String(p.label || "").replace(/\s+\d+\/\d+$/, "");
      const sdVal = p.remaining_sd != null ? ` · ±${Number(p.remaining_sd).toFixed(1)} SD` : "";
      return `${lbl} · <b>${wpPct(p).toFixed(1)}%</b> (${loPct(p).toFixed(0)}–${hiPct(p).toFixed(0)}%)${sdVal}`;
    };

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block;" role="img" aria-label="Smooth win probability trajectory with uncertainty ribbon">
        <defs>
          <linearGradient id="ckTrajGrad_${uid}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="${col}" stop-opacity="0.28" />
            <stop offset="100%" stop-color="${col}" stop-opacity="0.01" />
          </linearGradient>
        </defs>
        ${gridVals.sort((a, b) => a - b).map((v) => `
          <line x1="${pL}" x2="${W - pR}" y1="${yOf(v).toFixed(1)}" y2="${yOf(v).toFixed(1)}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="${v === 50 ? "4 3" : "none"}" />
          <text x="${pL - 5}" y="${(yOf(v) + 3.5).toFixed(1)}" text-anchor="end" fill="#8FA3B8" font-size="9.5" class="mono">${v}%</text>
        `).join("")}
        <path d="${bandPath}" fill="${bandFill}" />
        <path d="${areaPath}" fill="url(#ckTrajGrad_${uid})" />
        <path d="${smoothLine}" fill="none" stroke="${col}" stroke-width="2.4" stroke-linecap="round" />
        <line id="ckTrajGuide_${uid}" x1="${nowX.toFixed(1)}" x2="${nowX.toFixed(1)}" y1="${pT}" y2="${H - pB}" stroke="#38BDF8" stroke-dasharray="3 3" stroke-width="1.2" />
        ${pts.map((p, i) => {
          const isNow = i === nowIdx;
          const showLbl = isNow || i === 0 || i === pts.length - 1 || i % labelStep === 0;
          const lblTxt = String(p.label || "").replace(/\s+\d+\/\d+$/, "").slice(0, 5);
          return `<circle class="ck-traj-pt" data-pt-idx="${i}" cx="${xOf(i).toFixed(1)}" cy="${yOf(wpPct(p)).toFixed(1)}" r="${isNow ? "4" : "2.5"}" fill="${isNow ? "#38BDF8" : col}" stroke="#0D141C" stroke-width="1.2" />`
            + (showLbl ? `<text x="${xOf(i).toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="${isNow ? "#38BDF8" : "#8FA3B8"}" font-size="9.5" font-weight="${isNow ? "800" : "500"}">${_escapeSvgText(lblTxt)}</text>` : "")
            + `<rect class="ck-traj-hit" data-hit-idx="${i}" x="${(xOf(i) - colW / 2).toFixed(1)}" y="${pT}" width="${Math.max(12, colW).toFixed(1)}" height="${H - pT - pB}" fill="transparent" />`;
        }).join("")}
        <rect id="ckTrajTag_${uid}" x="${tagX.toFixed(1)}" y="${(pT - 2).toFixed(1)}" width="72" height="14" rx="3" fill="#0D141C" stroke="rgba(56,189,248,0.52)" stroke-width="0.7" />
        <text id="ckTrajTagTxt_${uid}" x="${(tagX + 36).toFixed(1)}" y="${(pT + 8).toFixed(1)}" text-anchor="middle" fill="#38BDF8" font-size="9.5" font-weight="800" class="mono">NOW ${nowWp.toFixed(1)}%</text>
      </svg>
      <div class="ck-traj-readout" id="ckTrajRead_${uid}">${fmtReadout(nowIdx)}</div>`;

    const guide = el.querySelector(`#ckTrajGuide_${uid}`);
    const readout = el.querySelector(`#ckTrajRead_${uid}`);
    const ptNodes = [...el.querySelectorAll(".ck-traj-pt")];
    const focusIdx = (idx) => {
      const gx = xOf(idx).toFixed(1);
      if (guide) { guide.setAttribute("x1", gx); guide.setAttribute("x2", gx); }
      if (readout) readout.innerHTML = fmtReadout(idx);
      ptNodes.forEach((c) => {
        const on = Number(c.dataset.ptIdx) === idx;
        c.setAttribute("r", on ? "4.5" : "2.5");
        c.setAttribute("fill", on ? "#38BDF8" : col);
      });
    };
    el.querySelectorAll("[data-hit-idx]").forEach((rect) => {
      const idx = Number(rect.dataset.hitIdx);
      rect.addEventListener("pointerenter", () => focusIdx(idx));
      rect.addEventListener("click", () => focusIdx(idx));
    });
  }

  function renderCompactDistSvg(container, data, isSimMode = false) {
    const el = typeof container === "string" ? document.querySelector(container) : container;
    if (!el) return;
    if (!data || !data.my || !data.opp || !Array.isArray(data.my.draws) || !Array.isArray(data.opp.draws)) {
      el.innerHTML = `<div class="muted" style="font-size:11.5px;padding:18px 6px;text-align:center;">Distribution overlap unavailable.</div>`;
      return;
    }
    const allSamples = data.my.draws.concat(data.opp.draws).map(Number).filter(Number.isFinite);
    if (allSamples.length < 4) {
      el.innerHTML = `<div class="muted" style="font-size:11.5px;padding:18px 6px;text-align:center;">Insufficient simulation samples.</div>`;
      return;
    }
    const uid = ++_ckSvgUid;
    const minX = Math.floor(Math.min(...allSamples) / 10) * 10 - 5;
    const maxX = Math.ceil(Math.max(...allSamples) / 10) * 10 + 5;
    const cMy = computeDensityCurve(data.my.draws, minX, maxX, 80);
    const cOpp = computeDensityCurve(data.opp.draws, minX, maxX, 80);
    const maxY = Math.max(0.5, ...cMy.y, ...cOpp.y) * 1.14;
    const W = 360, H = 138, pL = 14, pR = 14, pT = 18, pB = 22;
    const sx = (v) => pL + ((v - minX) / Math.max(1, maxX - minX)) * (W - pL - pR);
    const sy = (v) => pT + (H - pT - pB) - (v / maxY) * (H - pT - pB);
    const makePath = (c) => {
      const coords = c.x.map((xv, i) => [sx(xv), sy(c.y[i])]);
      const line = _smoothSvgPath(coords);
      return {
        line,
        area: `${line} L ${sx(c.x[c.x.length - 1]).toFixed(1)},${H - pB} L ${sx(c.x[0]).toFixed(1)},${H - pB} Z`,
      };
    };
    const pMy = makePath(cMy);
    const pOpp = makePath(cOpp);
    const myCol = isSimMode ? "#3B82F6" : "#31CF8E";
    const myMean = Number(data.my.mean || 0);
    const oppMean = Number(data.opp.mean || 0);
    const tickCount = 4;
    const ticks = Array.from({ length: tickCount + 1 }, (_, i) => minX + (i / tickCount) * (maxX - minX));

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block;" role="img" aria-label="Score distribution overlap between your team and opponent">
        <defs>
          <linearGradient id="ckDistMy_${uid}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="${myCol}" stop-opacity="0.34" />
            <stop offset="100%" stop-color="${myCol}" stop-opacity="0.02" />
          </linearGradient>
          <linearGradient id="ckDistOpp_${uid}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#FB7185" stop-opacity="0.28" />
            <stop offset="100%" stop-color="#FB7185" stop-opacity="0.02" />
          </linearGradient>
        </defs>
        <line x1="${pL}" x2="${W - pR}" y1="${H - pB}" y2="${H - pB}" stroke="rgba(148,163,184,0.18)" />
        <path d="${pOpp.area}" fill="url(#ckDistOpp_${uid})" />
        <path d="${pOpp.line}" fill="none" stroke="#FB7185" stroke-width="2.1" />
        <path d="${pMy.area}" fill="url(#ckDistMy_${uid})" />
        <path d="${pMy.line}" fill="none" stroke="${myCol}" stroke-width="2.3" />
        <line x1="${sx(oppMean).toFixed(1)}" x2="${sx(oppMean).toFixed(1)}" y1="${pT}" y2="${H - pB}" stroke="#FB7185" stroke-dasharray="3 3" stroke-width="1.2" />
        <line x1="${sx(myMean).toFixed(1)}" x2="${sx(myMean).toFixed(1)}" y1="${pT}" y2="${H - pB}" stroke="${myCol}" stroke-dasharray="3 3" stroke-width="1.2" />
        <text x="${Math.max(pL + 28, Math.min(W - pR - 28, sx(oppMean))).toFixed(1)}" y="${pT - 5}" text-anchor="middle" fill="#FB7185" font-size="9.5" font-weight="800" class="mono">OPP ${oppMean.toFixed(0)}</text>
        <text x="${Math.max(pL + 28, Math.min(W - pR - 28, sx(myMean))).toFixed(1)}" y="${pT - 5}" text-anchor="middle" fill="${myCol}" font-size="9.5" font-weight="800" class="mono">YOU ${myMean.toFixed(0)}</text>
        ${ticks.map((t) => `<text x="${sx(t).toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="#8FA3B8" font-size="9.5" class="mono">${t.toFixed(0)}</text>`).join("")}
      </svg>`;
  }

  global.ProCharts = {
    renderWinGauge,
    buildStaircaseSvg,
    renderCompactTrajectorySvg,
    renderCompactDistSvg,
    plotMatchupDist,
    plotMultiTeamDist,
    plotWinTrajectory,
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
