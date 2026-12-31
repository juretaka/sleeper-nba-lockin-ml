/* ProCharts v2 — Zero-Dependency Mobile-First Native SVG & HTML Chart Engine
 * Sleeper NBA Lock-In Pro Suite (Tunnel Nightcast Theme)
 *
 * Replaces Plotly with crisp, accessible SVG/HTML charts featuring:
 *  - touch-action: pan-y at 1× zoom (never hijacks page scroll)
 *  - 2-finger pinch zoom + Ctrl/Cmd+wheel zoom + − / + / Reset buttons
 *  - 1-finger drag pan only when zoomed > 1×
 *  - Docked live readout bars (works equally well on touch & desktop hover)
 *  - Clickable legends, lens switches & Manager Dossier hooks
 */
(function (global) {
  "use strict";

  const PALETTE = [
    "#38BDF8", "#F97316", "#31CF8E", "#60A5FA", "#FB7185",
    "#FBBF24", "#2DD4BF", "#A78BFA", "#34D399", "#F59E0B",
  ];

  const VERDICT_ORDER = [
    "League-Winner",
    "Steal",
    "Fair Value",
    "Injured (Elite When Healthy)",
    "Injured / Missed Time",
    "Healthy Slumper",
    "Performance Bust",
  ];

  const VERDICT_COLORS = {
    "League-Winner": "#10B981",
    "Steal": "#34D399",
    "Fair Value": "#94A3B8",
    "Injured (Elite When Healthy)": "#38BDF8",
    "Injured / Missed Time": "#818CF8",
    "Healthy Slumper": "#F59E0B",
    "Performance Bust": "#FB7185",
  };

  const FEAT_LABELS = {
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

  let _uid = 0;

  function _resolveEl(elOrId) {
    return typeof elOrId === "string" ? document.getElementById(elOrId) : elOrId;
  }

  function _esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function _clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function isCompactPlot(elOrId) {
    const el = _resolveEl(elOrId);
    const w = (el && el.clientWidth) || global.innerWidth || 900;
    return w < 580;
  }

  function hexToRgba(hex, alpha) {
    const h = String(hex || "#38BDF8").replace("#", "");
    const r = parseInt(h.slice(0, 2), 16) || 56;
    const g = parseInt(h.slice(2, 4), 16) || 189;
    const b = parseInt(h.slice(4, 6), 16) || 248;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  function _hexToRgb(hex) {
    const h = String(hex || "#38BDF8").replace("#", "");
    return [
      parseInt(h.slice(0, 2), 16) || 0,
      parseInt(h.slice(2, 4), 16) || 0,
      parseInt(h.slice(4, 6), 16) || 0,
    ];
  }

  function _lerpHex(c1, c2, t) {
    const u = _clamp(t, 0, 1);
    const a = _hexToRgb(c1);
    const b = _hexToRgb(c2);
    const r = Math.round(a[0] + (b[0] - a[0]) * u);
    const g = Math.round(a[1] + (b[1] - a[1]) * u);
    const bl = Math.round(a[2] + (b[2] - a[2]) * u);
    return `rgb(${r}, ${g}, ${bl})`;
  }

  function _divergingColor(val, maxAbs, negHex = "#FB7185", midHex = "#94A3B8", posHex = "#31CF8E") {
    const cap = Math.max(1e-6, Number(maxAbs) || 1);
    const norm = _clamp(Number(val || 0) / cap, -1, 1);
    return norm >= 0 ? _lerpHex(midHex, posHex, norm) : _lerpHex(midHex, negHex, -norm);
  }

  function _viridisColor(t) {
    const u = _clamp(t, 0, 1);
    if (u < 0.35) return _lerpHex("#440154", "#31688E", u / 0.35);
    if (u < 0.7) return _lerpHex("#31688E", "#35B779", (u - 0.35) / 0.35);
    return _lerpHex("#35B779", "#FDE725", (u - 0.7) / 0.3);
  }

  function _niceTicks(minV, maxV, target = 5) {
    const lo = Number(minV);
    const hi = Number(maxV);
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) {
      return [Number.isFinite(lo) ? lo : 0];
    }
    const span = hi - lo;
    const rawStep = span / Math.max(2, target);
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / mag;
    let step = mag;
    if (norm >= 7.5) step = 10 * mag;
    else if (norm >= 3.5) step = 5 * mag;
    else if (norm >= 1.5) step = 2 * mag;
    const start = Math.ceil(lo / step - 1e-9) * step;
    const ticks = [];
    for (let v = start; v <= hi + step * 1e-6 && ticks.length < 18; v += step) {
      const clean = Math.abs(v) < step * 1e-7 ? 0 : Number(v.toFixed(6));
      ticks.push(clean);
    }
    return ticks.length ? ticks : [lo, hi];
  }

  function _fmtTick(v, span) {
    const n = Number(v);
    if (!Number.isFinite(n)) return "";
    if (span <= 2.5) return n.toFixed(2).replace(/\.?0+$/, "");
    if (span <= 14) return n.toFixed(1).replace(/\.0$/, "");
    return Math.round(n).toString();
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

  function _humanFeat(k) {
    return FEAT_LABELS[k] || String(k || "")
      .replace(/_/g, " ")
      .replace(/\bfpts\b/gi, "FPTS")
      .replace(/\bewma\b/gi, "EWMA")
      .replace(/\bstd\b/gi, "SD")
      .replace(/\bavg\b/gi, "Avg")
      .replace(/\bdvp\b/gi, "DvP")
      .replace(/\b([a-z])/g, (m) => m.toUpperCase());
  }

  function computeDensityCurve(samples, gMin, gMax, nPts = 92) {
    const arr = (samples || []).map(Number).filter(Number.isFinite);
    if (arr.length < 2) {
      const m = arr[0] || 0;
      return { x: [m - 5, m, m + 5], y: [0, 10, 0] };
    }
    let sum = 0;
    let sum2 = 0;
    for (let i = 0; i < arr.length; i++) {
      sum += arr[i];
      sum2 += arr[i] * arr[i];
    }
    const mean = sum / arr.length;
    const sd = Math.sqrt(Math.max(1.0, sum2 / arr.length - mean * mean));
    const bw = Math.max(2.2, 1.06 * sd * Math.pow(arr.length, -0.2));
    const step = (gMax - gMin) / Math.max(10, nPts - 1);
    const invNorm = 1 / (arr.length * bw * Math.sqrt(2 * Math.PI));
    const x = [];
    const y = [];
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

  /* ── Shared Chart Shell + Native Zoom/Pan Engine ─────────────────── */

  function _clearElHeight(el) {
    if (!el) return;
    el.style.minHeight = "";
    el.style.height = "";
  }

  function _mountSvgChart(el, opts) {
    _clearElHeight(el);
    const o = opts || {};
    const zoomHtml = o.hasZoom
      ? `<div class="pc-zoom-bar" role="group" aria-label="Chart zoom controls">
          <button type="button" class="pc-zoom-btn" data-pc-zoom="out" aria-label="Zoom out" title="Zoom out">−</button>
          <span class="pc-zoom-lvl mono" data-pc-zoom-lbl>1.0×</span>
          <button type="button" class="pc-zoom-btn" data-pc-zoom="in" aria-label="Zoom in" title="Zoom in">+</button>
          <button type="button" class="pc-zoom-btn pc-zoom-reset" data-pc-zoom="reset" aria-label="Reset zoom" title="Reset zoom" disabled>Reset</button>
        </div>`
      : "";
    const hdrControls = (o.controlsHtml || "") + zoomHtml;
    const hdr = (o.title || hdrControls)
      ? `<div class="pc-hdr">
          <div class="pc-hdr-copy">
            ${o.title ? `<div class="pc-title">${o.title}</div>` : ""}
            ${o.subtitle ? `<div class="pc-sub">${o.subtitle}</div>` : ""}
          </div>
          ${hdrControls ? `<div class="pc-hdr-right">${hdrControls}</div>` : ""}
        </div>`
      : "";
    const readout = o.readoutHtml !== undefined
      ? `<div class="pc-readout" data-pc-readout aria-live="polite">${o.readoutHtml}</div>`
      : "";
    const body = `<div class="pc-stage" data-pc-stage>${o.svgHtml || ""}</div>`;
    const legend = o.legendHtml ? `<div class="pc-legend" data-pc-legend>${o.legendHtml}</div>` : "";
    const hint = o.hasZoom
      ? `<div class="pc-gesture-hint">Pinch or use +/− to zoom · Drag when zoomed · Double-tap to reset</div>`
      : "";

    el.innerHTML = `<div class="pc-shell ${o.extraClass || ""}">${hdr}${readout}${body}${legend}${hint}</div>`;
    return {
      shell: el.querySelector(".pc-shell"),
      stage: el.querySelector("[data-pc-stage]"),
      readout: el.querySelector("[data-pc-readout]"),
      legend: el.querySelector("[data-pc-legend]"),
      zoomBar: el.querySelector(".pc-zoom-bar"),
    };
  }

  /**
   * Wires normalized window zoom/pan ([u0, u1], [v0, v1] within [0, 1]).
   * Guarantees touch-action: pan-y at 1× zoom so page scrolling never sticks.
   */
  function _wireZoomAndPan(stageEl, zoomBarEl, viewState, opts, onRedraw) {
    if (!stageEl) return;
    const zoomY = Boolean(opts && opts.zoomY);
    const minSpan = (opts && opts.minSpan) || 0.18;

    const isZoomed = () => (viewState.u1 - viewState.u0) < 0.995 || (zoomY && (viewState.v1 - viewState.v0) < 0.995);

    const syncUi = () => {
      const zoomed = isZoomed();
      stageEl.classList.toggle("is-zoomed", zoomed);
      stageEl.style.touchAction = zoomed ? "none" : "pan-y";
      if (zoomBarEl) {
        const zLevel = Math.max(1 / Math.max(0.05, viewState.u1 - viewState.u0), zoomY ? 1 / Math.max(0.05, viewState.v1 - viewState.v0) : 1);
        const lbl = zoomBarEl.querySelector("[data-pc-zoom-lbl]");
        const rst = zoomBarEl.querySelector('[data-pc-zoom="reset"]');
        const zin = zoomBarEl.querySelector('[data-pc-zoom="in"]');
        const zout = zoomBarEl.querySelector('[data-pc-zoom="out"]');
        if (lbl) lbl.textContent = `${zLevel.toFixed(1)}×`;
        if (rst) rst.disabled = !zoomed;
        if (zout) zout.disabled = !zoomed;
        if (zin) zin.disabled = (viewState.u1 - viewState.u0) <= minSpan + 0.005;
      }
    };

    const clampWindow = () => {
      let uSpan = _clamp(viewState.u1 - viewState.u0, minSpan, 1);
      let u0 = _clamp(viewState.u0, 0, 1 - uSpan);
      viewState.u0 = u0;
      viewState.u1 = u0 + uSpan;
      if (zoomY) {
        let vSpan = _clamp(viewState.v1 - viewState.v0, minSpan, 1);
        let v0 = _clamp(viewState.v0, 0, 1 - vSpan);
        viewState.v0 = v0;
        viewState.v1 = v0 + vSpan;
      } else {
        viewState.v0 = 0;
        viewState.v1 = 1;
      }
    };

    const zoomAt = (factor, fx = 0.5, fy = 0.5) => {
      const uSpan = viewState.u1 - viewState.u0;
      const newUSpan = _clamp(uSpan * factor, minSpan, 1);
      const uAnchor = viewState.u0 + uSpan * _clamp(fx, 0, 1);
      viewState.u0 = uAnchor - newUSpan * _clamp(fx, 0, 1);
      viewState.u1 = viewState.u0 + newUSpan;
      if (zoomY) {
        const vSpan = viewState.v1 - viewState.v0;
        const newVSpan = _clamp(vSpan * factor, minSpan, 1);
        const vAnchor = viewState.v0 + vSpan * _clamp(fy, 0, 1);
        viewState.v0 = vAnchor - newVSpan * _clamp(fy, 0, 1);
        viewState.v1 = viewState.v0 + newVSpan;
      }
      clampWindow();
      syncUi();
      onRedraw();
    };

    const resetZoom = () => {
      viewState.u0 = 0;
      viewState.u1 = 1;
      viewState.v0 = 0;
      viewState.v1 = 1;
      syncUi();
      onRedraw();
    };

    if (zoomBarEl) {
      zoomBarEl.querySelectorAll("[data-pc-zoom]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const act = btn.dataset.pcZoom;
          if (act === "in") zoomAt(0.7, 0.5, 0.5);
          else if (act === "out") zoomAt(1.42, 0.5, 0.5);
          else if (act === "reset") resetZoom();
        });
      });
    }

    stageEl.addEventListener("dblclick", (ev) => {
      if (isZoomed()) {
        ev.preventDefault();
        resetZoom();
      }
    });

    stageEl.addEventListener("wheel", (ev) => {
      if (!(ev.ctrlKey || ev.metaKey)) return;
      ev.preventDefault();
      const rect = stageEl.getBoundingClientRect();
      const fx = rect.width ? (ev.clientX - rect.left) / rect.width : 0.5;
      const fy = rect.height ? 1 - (ev.clientY - rect.top) / rect.height : 0.5;
      zoomAt(ev.deltaY < 0 ? 0.8 : 1.25, fx, fy);
    }, { passive: false });

    // Pointer-based drag pan (when zoomed) + 2-finger pinch zoom
    const pointers = new Map();
    let dragStart = null;
    let pinchStart = null;
    let lastTap = 0;

    stageEl.addEventListener("pointerdown", (ev) => {
      if (ev.pointerType === "mouse" && ev.button !== 0) return;
      pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });

      if (pointers.size === 2) {
        const pts = [...pointers.values()];
        const dx = pts[1].x - pts[0].x;
        const dy = pts[1].y - pts[0].y;
        const rect = stageEl.getBoundingClientRect();
        pinchStart = {
          dist: Math.max(12, Math.hypot(dx, dy)),
          u0: viewState.u0,
          u1: viewState.u1,
          v0: viewState.v0,
          v1: viewState.v1,
          fx: rect.width ? ((pts[0].x + pts[1].x) / 2 - rect.left) / rect.width : 0.5,
          fy: rect.height ? 1 - ((pts[0].y + pts[1].y) / 2 - rect.top) / rect.height : 0.5,
        };
        dragStart = null;
        return;
      }

      if (isZoomed() && pointers.size === 1) {
        dragStart = {
          x: ev.clientX,
          y: ev.clientY,
          u0: viewState.u0,
          u1: viewState.u1,
          v0: viewState.v0,
          v1: viewState.v1,
        };
        stageEl.classList.add("is-dragging");
      }

      if (ev.pointerType === "touch" && pointers.size === 1) {
        const now = Date.now();
        if (now - lastTap < 280 && isZoomed()) {
          resetZoom();
        }
        lastTap = now;
      }
    });

    stageEl.addEventListener("pointermove", (ev) => {
      if (!pointers.has(ev.pointerId)) return;
      pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });

      if (pointers.size === 2 && pinchStart) {
        ev.preventDefault();
        const pts = [...pointers.values()];
        const dist = Math.max(12, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
        const scale = _clamp(pinchStart.dist / dist, 0.2, 5);
        const origU = pinchStart.u1 - pinchStart.u0;
        const newU = _clamp(origU * scale, minSpan, 1);
        viewState.u0 = pinchStart.u0 + (origU - newU) * _clamp(pinchStart.fx, 0, 1);
        viewState.u1 = viewState.u0 + newU;
        if (zoomY) {
          const origV = pinchStart.v1 - pinchStart.v0;
          const newV = _clamp(origV * scale, minSpan, 1);
          viewState.v0 = pinchStart.v0 + (origV - newV) * _clamp(pinchStart.fy, 0, 1);
          viewState.v1 = viewState.v0 + newV;
        }
        clampWindow();
        syncUi();
        onRedraw();
        return;
      }

      if (dragStart && isZoomed() && pointers.size === 1) {
        ev.preventDefault();
        const rect = stageEl.getBoundingClientRect();
        const pw = Math.max(120, rect.width * 0.84);
        const ph = Math.max(120, rect.height * 0.78);
        const uSpan = dragStart.u1 - dragStart.u0;
        const du = ((dragStart.x - ev.clientX) / pw) * uSpan;
        viewState.u0 = dragStart.u0 + du;
        viewState.u1 = dragStart.u0 + du + uSpan;
        if (zoomY) {
          const vSpan = dragStart.v1 - dragStart.v0;
          const dv = ((ev.clientY - dragStart.y) / ph) * vSpan;
          viewState.v0 = dragStart.v0 + dv;
          viewState.v1 = dragStart.v0 + dv + vSpan;
        }
        clampWindow();
        onRedraw();
      }
    });

    const endPtr = (ev) => {
      pointers.delete(ev.pointerId);
      if (pointers.size < 2) pinchStart = null;
      if (pointers.size === 0) {
        dragStart = null;
        stageEl.classList.remove("is-dragging");
      }
    };
    stageEl.addEventListener("pointerup", endPtr);
    stageEl.addEventListener("pointercancel", endPtr);
    stageEl.addEventListener("pointerleave", (ev) => {
      if (ev.pointerType === "mouse") endPtr(ev);
    });

    syncUi();
  }

  /* ── 1. Win Odds Semi-Circular Gauge (SVG) ───────────────────────── */

  function renderWinGauge(container, winProb, lowProb, highProb, marginSd, title = "Matchup Win Odds & Uncertainty") {
    const el = typeof container === "string" ? document.querySelector(container) : container;
    if (!el) return;
    if (winProb === null || winProb === undefined) {
      el.innerHTML = `<div class="kpi-lbl">Matchup Win Odds</div><div class="kpi-val kpi-cyan">BYE WEEK</div><div class="kpi-sub">No opponent this week</div>`;
      return;
    }
    const p = _clamp(Number(winProb), 0, 1);
    const pct = p * 100;
    const pLo = lowProb != null ? _clamp(Number(lowProb), 0, p) : p;
    const pHi = highProb != null ? _clamp(Number(highProb), p, 1) : p;
    const pctLo = Math.round(pLo * 100);
    const pctHi = Math.round(pHi * 100);

    const cx = 120;
    const cy = 110;
    const r = 78;
    const pt = (prob, rad) => {
      const a = Math.PI * (1 - prob);
      return [cx + rad * Math.cos(a), cy - rad * Math.sin(a)];
    };

    const [x0, y0] = pt(0, r);
    const [x1, y1] = pt(1, r);
    const [xp, yp] = pt(p, r);
    const [xLo, yLo] = pt(pLo, r);
    const [xHi, yHi] = pt(pHi, r);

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
    const color = pct >= 58 ? "#31CF8E" : (pct >= 42 ? "#F59E0B" : "#FB7185");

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
    const sdTxt = marginSd != null ? `Margin SD ±${Number(marginSd).toFixed(1)} pts` : "";
    const gradId = `nytWinGrad_${++_uid}`;

    el.innerHTML = `
      <div style="text-align:center;width:100%;">
        <div class="kpi-lbl" style="margin-bottom:2px;">${_esc(title)}</div>
        <svg viewBox="0 0 240 128" style="width:100%;max-width:240px;overflow:visible;">
          <defs>
            <linearGradient id="${gradId}" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stop-color="#FB7185" />
              <stop offset="46%" stop-color="#F59E0B" />
              <stop offset="68%" stop-color="#38BDF8" />
              <stop offset="100%" stop-color="#31CF8E" />
            </linearGradient>
          </defs>
          <path d="M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${r} ${r} 0 0 1 ${x1.toFixed(1)} ${y1.toFixed(1)}"
                fill="none" stroke="url(#${gradId})" stroke-opacity="0.28" stroke-width="13" stroke-linecap="round" />
          ${p > 0.01 ? `<path d="M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${r} ${r} 0 0 1 ${xp.toFixed(1)} ${yp.toFixed(1)}"
                fill="none" stroke="url(#${gradId})" stroke-opacity="0.92" stroke-width="13" stroke-linecap="round" />` : ""}
          ${hasCone ? `<path d="${wedgePath}" fill="${color}" fill-opacity="0.14" />` : ""}
          ${hasCone ? `<path d="${rangeArcPath}" fill="none" stroke="#F8FAFC" stroke-opacity="0.72" stroke-width="4" stroke-linecap="round" />` : ""}
          ${ticks}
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

  /* ── 2. Shared Multi-Curve Density Plot Engine (Matchup + Multi) ─── */

  function _renderDensityChart(el, cfg) {
    const compact = isCompactPlot(el);
    const series = (cfg.series || []).filter((s) => s && Array.isArray(s.draws) && s.draws.length > 0);
    if (!series.length) {
      el.innerHTML = `<div class="muted" style="padding:20px;text-align:center;">Insufficient simulation samples.</div>`;
      return;
    }

    const allPts = series.flatMap((s) => s.draws).map(Number).filter(Number.isFinite);
    const rawMin = allPts.length ? Math.min(...allPts) - 10 : 120;
    const rawMax = allPts.length ? Math.max(...allPts) + 10 : 280;
    const minX0 = Math.floor(rawMin / 10) * 10;
    const maxX0 = Math.ceil(rawMax / 10) * 10;
    const spanX0 = Math.max(20, maxX0 - minX0);

    const curves = series.map((s) => {
      const c = computeDensityCurve(s.draws, minX0, maxX0, 96);
      const peakIdx = c.y.reduce((best, val, idx) => (val > c.y[best] ? idx : best), 0);
      return {
        ...s,
        c,
        peakX: c.x[peakIdx],
        peakY: c.y[peakIdx],
      };
    });

    const view = { u0: 0, u1: 1, v0: 0, v1: 1 };
    const hidden = new Set();
    let spotlightIdx = null;
    let activeX = null;

    const uid = ++_uid;
    const legendHtml = curves.map((s, i) => `
      <button type="button" class="pc-legend-chip active" data-pc-idx="${i}" aria-pressed="true" title="Toggle or spotlight ${_esc(s.shortLabel || s.label)}">
        <span class="pc-dot" style="background:${s.color};"></span>
        <span>${_esc(s.label)}</span>
      </button>
    `).join("");

    const defaultReadout = () => {
      const vis = curves.filter((_, i) => !hidden.has(i));
      if (!vis.length) return `All series hidden — tap a legend pill below.`;
      const parts = vis.slice(0, 3).map((s) => {
        const rng = s.p10 != null && s.p90 != null ? ` (${Number(s.p10).toFixed(0)}–${Number(s.p90).toFixed(0)})` : "";
        return `<span class="pc-ro-item"><b style="color:${s.color};">${_esc(s.shortLabel || s.name)}</b> ${Number(s.mean).toFixed(1)}${rng}</span>`;
      });
      if (vis.length > 3) parts.push(`<span class="muted">+${vis.length - 3} more</span>`);
      return parts.join(`<span class="pc-ro-sep">·</span>`) + `<span class="pc-ro-tip"> · Scrub curve</span>`;
    };

    const parts = _mountSvgChart(el, {
      title: cfg.title,
      subtitle: cfg.subtitle,
      hasZoom: true,
      readoutHtml: defaultReadout(),
      legendHtml,
      extraClass: "pc-density",
    });

    const W = compact ? 360 : 720;
    const H = compact ? 228 : 258;
    const ml = compact ? 36 : 44;
    const mr = 14;
    const mt = 28;
    const mb = 34;
    const pw = W - ml - mr;
    const ph = H - mt - mb;
    const clipId = `pcDistClip_${uid}`;

    const interpY = (c, xv) => {
      if (!c.x.length) return 0;
      if (xv <= c.x[0] || xv >= c.x[c.x.length - 1]) return 0;
      const step = (c.x[c.x.length - 1] - c.x[0]) / Math.max(1, c.x.length - 1);
      const fi = _clamp((xv - c.x[0]) / Math.max(1e-6, step), 0, c.x.length - 1);
      const i0 = Math.floor(fi);
      const i1 = Math.min(c.x.length - 1, i0 + 1);
      const t = fi - i0;
      return c.y[i0] * (1 - t) + c.y[i1] * t;
    };

    const updateReadout = (xv) => {
      if (!parts.readout) return;
      if (xv == null) {
        parts.readout.innerHTML = defaultReadout();
        return;
      }
      const vis = curves
        .map((s, i) => ({ s, i }))
        .filter(({ i }) => !hidden.has(i));
      const ranked = vis
        .map(({ s }) => ({ s, d: interpY(s.c, xv) }))
        .sort((a, b) => b.d - a.d)
        .slice(0, 4);
      parts.readout.innerHTML = `<span class="pc-ro-x mono">${xv.toFixed(1)} FPTS</span>`
        + ranked.map(({ s, d }) => `<span class="pc-ro-sep">·</span><span class="pc-ro-item"><b style="color:${s.color};">${_esc(s.shortLabel || s.name)}</b> ${d.toFixed(2)}%</span>`).join("");
    };

    const draw = () => {
      const xMin = minX0 + view.u0 * spanX0;
      const xMax = minX0 + view.u1 * spanX0;
      const visCurves = curves.map((s, i) => ({ s, i })).filter(({ i }) => !hidden.has(i));
      let maxY = 0.5;
      visCurves.forEach(({ s }) => {
        for (let k = 0; k < s.c.x.length; k++) {
          if (s.c.x[k] >= xMin && s.c.x[k] <= xMax && s.c.y[k] > maxY) {
            maxY = s.c.y[k];
          }
        }
      });
      maxY *= 1.18;

      const sx = (v) => ml + ((v - xMin) / Math.max(1, xMax - xMin)) * pw;
      const sy = (v) => mt + ph - (v / maxY) * ph;
      const xTicks = _niceTicks(xMin, xMax, compact ? 5 : 7);
      const yTicks = _niceTicks(0, maxY, 4);

      const defs = `<defs>
        <clipPath id="${clipId}"><rect x="${ml}" y="${mt - 14}" width="${pw}" height="${ph + 14}" /></clipPath>
        ${curves.map((s, i) => `
          <linearGradient id="pcDg_${uid}_${i}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="${s.color}" stop-opacity="${s.fillAlpha != null ? s.fillAlpha : (curves.length <= 2 ? 0.30 : 0.14)}" />
            <stop offset="100%" stop-color="${s.color}" stop-opacity="0.01" />
          </linearGradient>
        `).join("")}
      </defs>`;

      const grid = yTicks.map((t) => `
        <line x1="${ml}" x2="${W - mr}" y1="${sy(t).toFixed(1)}" y2="${sy(t).toFixed(1)}" stroke="rgba(148,163,184,0.10)" />
        <text x="${ml - 6}" y="${(sy(t) + 3.5).toFixed(1)}" text-anchor="end" fill="#8FA3B8" font-size="9.5" class="mono">${_fmtTick(t, maxY)}</text>
      `).join("") + xTicks.map((t) => `
        <line x1="${sx(t).toFixed(1)}" x2="${sx(t).toFixed(1)}" y1="${mt}" y2="${mt + ph}" stroke="rgba(148,163,184,0.08)" />
        <text x="${sx(t).toFixed(1)}" y="${H - 15}" text-anchor="middle" fill="#8FA3B8" font-size="9.5" class="mono">${_fmtTick(t, xMax - xMin)}</text>
      `).join("");

      const shapes = visCurves.map(({ s, i }) => {
        const dimmed = spotlightIdx != null && spotlightIdx !== i;
        const coords = s.c.x.map((xv, k) => [sx(xv), sy(s.c.y[k])]);
        const line = _smoothSvgPath(coords);
        const area = `${line} L ${sx(s.c.x[s.c.x.length - 1]).toFixed(1)},${mt + ph} L ${sx(s.c.x[0]).toFixed(1)},${mt + ph} Z`;
        const mx = sx(Number(s.mean || 0));
        const dash = s.dash ? `stroke-dasharray="${s.dash}"` : "";
        return `
          <g opacity="${dimmed ? "0.18" : "1"}">
            <path d="${area}" fill="url(#pcDg_${uid}_${i})" />
            <path d="${line}" fill="none" stroke="${s.color}" stroke-width="${s.width || (curves.length <= 2 ? 2.6 : 2.1)}" ${dash} stroke-linecap="round" />
            <line x1="${mx.toFixed(1)}" x2="${mx.toFixed(1)}" y1="${mt}" y2="${mt + ph}" stroke="${s.color}" stroke-opacity="0.72" stroke-width="1.4" stroke-dasharray="4 3" />
          </g>`;
      }).join("");

      // Anti-collision mean labels for up to 3 curves
      let labelsHtml = "";
      if (visCurves.length <= 3) {
        const placed = [];
        const sortedLbls = visCurves
          .map(({ s, i }) => ({
            s,
            i,
            x: _clamp(sx(Number(s.mean || 0)), ml + 30, W - mr - 30),
            txt: `${s.shortLabel || s.name} ${Number(s.mean).toFixed(0)}`,
          }))
          .sort((a, b) => a.x - b.x);
        sortedLbls.forEach((lbl) => {
          let row = 0;
          if (placed.some((p) => Math.abs(p.x - lbl.x) < 64 && p.row === 0)) row = 1;
          placed.push({ x: lbl.x, row });
          const ly = row === 0 ? mt - 7 : mt + 10;
          labelsHtml += `<text x="${lbl.x.toFixed(1)}" y="${ly}" text-anchor="middle" fill="${lbl.s.color}" stroke="#0D141C" stroke-width="3.2" paint-order="stroke" stroke-linejoin="round" font-size="9.5" font-weight="800" class="mono">${_esc(lbl.txt)}</text>`;
        });
      }

      let cursorHtml = "";
      if (activeX != null && activeX >= xMin && activeX <= xMax) {
        const cx = sx(activeX);
        cursorHtml = `<line x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${mt}" y2="${mt + ph}" stroke="#F4F7FA" stroke-opacity="0.45" stroke-width="1.2" stroke-dasharray="3 3" />`
          + visCurves.map(({ s }) => {
            const dy = interpY(s.c, activeX);
            return `<circle cx="${cx.toFixed(1)}" cy="${sy(dy).toFixed(1)}" r="3.8" fill="${s.color}" stroke="#0D141C" stroke-width="1.4" />`;
          }).join("");
      }

      parts.stage.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" class="pc-svg" role="img" aria-label="${_esc(cfg.title || "Score distribution curves")}">
          ${defs}
          ${grid}
          <g clip-path="url(#${clipId})">${shapes}${cursorHtml}</g>
          ${labelsHtml}
          <line x1="${ml}" x2="${W - mr}" y1="${mt + ph}" y2="${mt + ph}" stroke="#253445" stroke-width="1" />
          <text x="${(ml + W - mr) / 2}" y="${H - 3}" text-anchor="middle" fill="#8FA3B8" font-size="9.5">${_esc(cfg.xTitle || "Final Weekly FPTS")}</text>
          <text x="11" y="${mt + ph / 2}" text-anchor="middle" fill="#8FA3B8" font-size="9" transform="rotate(-90 11 ${mt + ph / 2})">Density %</text>
        </svg>`;
    };

    const scrubAtClientX = (clientX) => {
      const svg = parts.stage.querySelector("svg");
      if (!svg) return;
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const svgX = ((clientX - rect.left) / rect.width) * W;
      const xMin = minX0 + view.u0 * spanX0;
      const xMax = minX0 + view.u1 * spanX0;
      activeX = xMin + _clamp((svgX - ml) / pw, 0, 1) * (xMax - xMin);
      updateReadout(activeX);
      draw();
    };

    parts.stage.addEventListener("pointermove", (ev) => {
      if (parts.stage.classList.contains("is-dragging")) return;
      if (ev.pointerType === "mouse" || ev.buttons === 1) scrubAtClientX(ev.clientX);
    });
    parts.stage.addEventListener("click", (ev) => scrubAtClientX(ev.clientX));
    parts.stage.addEventListener("pointerleave", (ev) => {
      if (ev.pointerType === "mouse") {
        activeX = null;
        updateReadout(null);
        draw();
      }
    });

    if (parts.legend) {
      parts.legend.querySelectorAll("[data-pc-idx]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.dataset.pcIdx);
          if (cfg.spotlightMode) {
            spotlightIdx = spotlightIdx === idx ? null : idx;
            parts.legend.querySelectorAll("[data-pc-idx]").forEach((b) => {
              const bi = Number(b.dataset.pcIdx);
              const on = spotlightIdx == null || spotlightIdx === bi;
              b.classList.toggle("active", on);
              b.setAttribute("aria-pressed", spotlightIdx === bi ? "true" : "false");
            });
          } else {
            if (hidden.has(idx)) hidden.delete(idx);
            else if (curves.length - hidden.size > 1) hidden.add(idx);
            const isOn = !hidden.has(idx);
            btn.classList.toggle("active", isOn);
            btn.setAttribute("aria-pressed", isOn ? "true" : "false");
          }
          updateReadout(activeX);
          draw();
        });
      });
    }

    _wireZoomAndPan(parts.stage, parts.zoomBar, view, { zoomY: false, minSpan: 0.2 }, draw);
    draw();
  }

  function plotMatchupDist(elId, matchup, overlayScenarios = []) {
    const el = _resolveEl(elId);
    if (!el || !matchup || !matchup.opp) return;
    const overlays = Array.isArray(overlayScenarios)
      ? overlayScenarios.filter((s) => s && Array.isArray(s.draws) && s.draws.length > 0)
      : [];

    if (overlays.length > 0) {
      const series = [
        {
          name: matchup.opp.display_name,
          shortLabel: String(matchup.opp.display_name || "OPP").slice(0, 10),
          label: `${matchup.opp.display_name} (${Number(matchup.opp.mean).toFixed(1)})`,
          draws: matchup.opp.draws,
          mean: matchup.opp.mean,
          p10: matchup.opp.p10,
          p90: matchup.opp.p90,
          color: "#F97316",
          dash: "4 3",
          width: 2.0,
          fillAlpha: 0.10,
        },
        ...overlays.map((s) => ({
          name: s.label,
          shortLabel: String(s.label || "Sim").slice(0, 12),
          label: `${s.label} (${s.winProbTxt ? `${s.winProbTxt} · ` : ""}EV ${Number(s.mean).toFixed(1)})`,
          draws: s.draws,
          mean: s.mean,
          color: s.color || "#38BDF8",
          width: s.isActive ? 2.9 : 2.1,
          fillAlpha: s.isActive ? 0.22 : 0.10,
        })),
      ];
      _renderDensityChart(el, {
        title: `Scenario Overlay (${overlays.length} vs ${matchup.opp.display_name})`,
        xTitle: "Final Weekly FPTS",
        series,
      });
      return;
    }

    const wpTxt = matchup.win_prob != null ? `${(matchup.win_prob * 100).toFixed(1)}% Win Odds` : "";
    const mTxt = matchup.margin_mean != null
      ? `${matchup.margin_mean >= 0 ? "+" : ""}${Number(matchup.margin_mean).toFixed(1)} Margin`
      : "";
    _renderDensityChart(el, {
      title: `Score Distributions`,
      subtitle: [wpTxt, mTxt].filter(Boolean).join(" · "),
      xTitle: "Final Weekly FPTS",
      series: [
        {
          name: matchup.my.display_name,
          shortLabel: String(matchup.my.display_name || "YOU").slice(0, 12),
          label: `${matchup.my.display_name} (${Number(matchup.my.mean).toFixed(1)} · ${Number(matchup.my.p10).toFixed(0)}–${Number(matchup.my.p90).toFixed(0)})`,
          draws: matchup.my.draws,
          mean: matchup.my.mean,
          p10: matchup.my.p10,
          p90: matchup.my.p90,
          color: "#38BDF8",
        },
        {
          name: matchup.opp.display_name,
          shortLabel: String(matchup.opp.display_name || "OPP").slice(0, 12),
          label: `${matchup.opp.display_name} (${Number(matchup.opp.mean).toFixed(1)} · ${Number(matchup.opp.p10).toFixed(0)}–${Number(matchup.opp.p90).toFixed(0)})`,
          draws: matchup.opp.draws,
          mean: matchup.opp.mean,
          p10: matchup.opp.p10,
          p90: matchup.opp.p90,
          color: "#FB7185",
        },
      ],
    });
  }

  function plotMultiTeamDist(elId, teamsList) {
    const el = _resolveEl(elId);
    if (!el || !Array.isArray(teamsList) || !teamsList.length) return;
    _renderDensityChart(el, {
      title: teamsList.length === 2
        ? `${teamsList[0].display_name} vs ${teamsList[1].display_name}`
        : `Multi-Team Comparison (${teamsList.length} Teams)`,
      subtitle: "Tap a team pill below to spotlight its curve",
      xTitle: "Projected Weekly FPTS",
      spotlightMode: teamsList.length > 2,
      series: teamsList.map((t, idx) => ({
        name: t.display_name,
        shortLabel: String(t.display_name || `T${idx + 1}`).slice(0, 12),
        label: `${t.display_name} (${Number(t.mean).toFixed(1)} · ${Number(t.p10).toFixed(0)}–${Number(t.p90).toFixed(0)})`,
        draws: t.draws_sample || [],
        mean: t.mean,
        p10: t.p10,
        p90: t.p90,
        color: PALETTE[idx % PALETTE.length],
        fillAlpha: teamsList.length <= 2 ? 0.22 : 0.10,
      })),
    });
  }

  /* ── 3. Positional Comparison (Crisp Native HTML Grouped Bars) ───── */

  function plotPosComparison(elId, teamName, posRows) {
    const el = _resolveEl(elId);
    if (!el || !Array.isArray(posRows) || !posRows.length) return;
    const maxVal = Math.max(1, ...posRows.flatMap((r) => [Number(r.team_ev) || 0, Number(r.league_avg_ev) || 0])) * 1.08;
    const rowsHtml = posRows.map((r) => {
      const myV = Number(r.team_ev) || 0;
      const avgV = Number(r.league_avg_ev) || 0;
      const diff = myV - avgV;
      const wMy = _clamp((myV / maxVal) * 100, 0, 100).toFixed(1);
      const wAvg = _clamp((avgV / maxVal) * 100, 0, 100).toFixed(1);
      const dCls = diff >= 0.3 ? "pos-pos" : (diff <= -0.3 ? "pos-neg" : "pos-flat");
      const dSgn = diff > 0 ? "+" : "";
      return `
        <div class="pc-pos-row">
          <div class="pc-pos-head">
            <span class="pc-pos-lbl">${_esc(r.group)}</span>
            <span class="pc-pos-nums mono"><b>${myV.toFixed(1)}</b> <span class="muted">vs ${avgV.toFixed(1)}</span></span>
            <span class="pc-pos-delta mono ${dCls}">${dSgn}${diff.toFixed(1)}</span>
          </div>
          <div class="pc-pos-tracks">
            <div class="pc-pos-bar-wrap"><span class="pc-pos-bar" style="width:${wMy}%;background:#38BDF8;"></span></div>
            <div class="pc-pos-bar-wrap is-avg"><span class="pc-pos-bar" style="width:${wAvg}%;background:#475569;"></span></div>
          </div>
        </div>`;
    }).join("");

    _mountSvgChart(el, {
      title: "Positional Strength vs. League Average",
      subtitle: "Weekly EV by position group",
      svgHtml: `<div class="pc-pos-list">${rowsHtml}</div>`,
      legendHtml: `
        <span class="pc-legend-static"><span class="pc-dot" style="background:#38BDF8;"></span>${_esc(teamName || "Your Team")}</span>
        <span class="pc-legend-static"><span class="pc-dot" style="background:#475569;"></span>League Avg</span>`,
    });
  }

  /* ── 4. Playoff, Bye & Title Odds (Interactive Lens + Dossier Hook) ─ */

  function plotPowerOdds(elId, rows) {
    const el = _resolveEl(elId);
    if (!el || !Array.isArray(rows) || !rows.length) return;
    let lens = "all";

    const lensBtns = [
      ["all", "All"],
      ["champ", "Title"],
      ["bye", "Bye"],
      ["playoff", "Playoff"],
    ].map(([k, lbl]) => `<button type="button" class="pc-lens-btn ${k === lens ? "active" : ""}" data-pc-lens="${k}">${lbl}</button>`).join("");

    const parts = _mountSvgChart(el, {
      title: "Playoff, Bye & Championship Odds",
      subtitle: "Tap any manager row to open their Dossier",
      controlsHtml: `<div class="pc-lens-group" role="tablist" aria-label="Odds lens">${lensBtns}</div>`,
      legendHtml: `
        <span class="pc-legend-static"><span class="pc-dot" style="background:#38BDF8;"></span>Playoff %</span>
        <span class="pc-legend-static"><span class="pc-dot" style="background:#60A5FA;"></span>Top-2 Bye %</span>
        <span class="pc-legend-static"><span class="pc-dot" style="background:#31CF8E;"></span>Title %</span>`,
    });

    const sortKey = () => (lens === "champ" ? "champ_pct" : (lens === "bye" ? "bye_pct" : "playoff_pct"));

    const draw = () => {
      const sk = sortKey();
      const sorted = [...rows].sort((a, b) => (Number(b[sk]) || 0) - (Number(a[sk]) || 0));
      const bar = (val, col, show) => show
        ? `<div class="pc-odds-track"><span class="pc-odds-fill" style="width:${_clamp(Number(val) || 0, 0, 100).toFixed(1)}%;background:${col};"></span></div>`
        : "";
      parts.stage.innerHTML = `<div class="pc-odds-list">${sorted.map((r, i) => {
        const po = Number(r.playoff_pct) || 0;
        const bye = Number(r.bye_pct) || 0;
        const ch = Number(r.champ_pct) || 0;
        const primaryVal = lens === "champ" ? ch : (lens === "bye" ? bye : po);
        const primaryCol = lens === "champ" ? "#31CF8E" : (lens === "bye" ? "#60A5FA" : "#38BDF8");
        return `
          <button type="button" class="pc-odds-row" data-dossier-manager="${_esc(r.team)}">
            <span class="pc-odds-rank mono">${i + 1}</span>
            <span class="pc-odds-name">${_esc(r.team)}</span>
            <span class="pc-odds-bars">
              ${lens === "all"
                ? `${bar(po, "#38BDF8", true)}${bar(bye, "#60A5FA", true)}${bar(ch, "#31CF8E", true)}`
                : bar(primaryVal, primaryCol, true)}
            </span>
            <span class="pc-odds-vals mono">
              ${lens === "all"
                ? `<span style="color:#38BDF8;">${po.toFixed(0)}%</span><span class="muted">/</span><span style="color:#60A5FA;">${bye.toFixed(0)}%</span><span class="muted">/</span><span style="color:#31CF8E;">${ch.toFixed(0)}%</span>`
                : `<b style="color:${primaryCol};">${primaryVal.toFixed(1)}%</b>`}
            </span>
          </button>`;
      }).join("")}</div>`;
    };

    if (parts.shell) {
      parts.shell.querySelectorAll("[data-pc-lens]").forEach((btn) => {
        btn.addEventListener("click", () => {
          lens = btn.dataset.pcLens;
          parts.shell.querySelectorAll("[data-pc-lens]").forEach((b) => b.classList.toggle("active", b.dataset.pcLens === lens));
          draw();
        });
      });
    }
    draw();
  }

  /* ── 5. Win% & Projected Score Trajectory (Aligned 2-Panel SVG) ─── */

  function plotWinTrajectory(elId, traj) {
    const el = _resolveEl(elId);
    if (!el || !traj || !Array.isArray(traj.points) || !traj.points.length) return;
    const compact = isCompactPlot(el);
    const pts = traj.points;
    const n = pts.length;
    const hasProj = pts.some((p) => p.proj_a != null || p.proj_b != null);
    const nowIdx = Math.max(0, pts.findIndex((p) => p.phase === "now"));

    let focusIdx = nowIdx;
    const view = { u0: 0, u1: 1, v0: 0, v1: 1 };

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

    const fmtReadout = (idx) => {
      const p = pts[idx] || pts[0];
      const wp = (Number(p.win_prob || 0) * 100).toFixed(1);
      const sd = Number(p.remaining_sd || 0).toFixed(1);
      const projBit = (p.proj_a != null && p.proj_b != null)
        ? ` · Proj <b>${Number(p.proj_a).toFixed(1)}</b>–<b>${Number(p.proj_b).toFixed(1)}</b>`
        : "";
      const topC = Array.isArray(p.contributors) && p.contributors[0] ? p.contributors[0] : null;
      const cBit = topC
        ? (topC.is_past
          ? ` · ${shortPlayerSurname(topC.player_name)} ${topC.win_pct_delta >= 0 ? "+" : ""}${topC.win_pct_delta.toFixed(1)}%`
          : ` · ${shortPlayerSurname(topC.player_name)} ±${topC.win_pct_swing.toFixed(1)}%`)
        : "";
      let snapTag = "";
      if (p.is_snapshot) {
        if (p.snapshot_kind === "start_frozen") snapTag = ` · <span class="pc-snap-tag is-frozen">Frozen Start</span>`;
        else if (p.snapshot_kind === "eod_frozen") snapTag = ` · <span class="pc-snap-tag is-frozen">Frozen EOD</span>`;
        else snapTag = ` · <span class="pc-snap-tag is-frozen">Snapshot</span>`;
      } else if (p.phase === "past" || p.phase === "start") {
        snapTag = ` · <span class="pc-snap-tag is-est">Est.</span>`;
      }
      return `<span class="pc-ro-x">${_esc(p.label)}</span> · <b style="color:#38BDF8;">${wp}%</b> Win% · <span class="muted">±${sd} SD</span>${projBit}${cBit}${snapTag}`;
    };

    const parts = _mountSvgChart(el, {
      title: `${traj.team_a} vs ${traj.team_b} — Win% Trajectory`,
      subtitle: hasProj ? "Win odds + remaining SD decay & projected score timeline" : "Win odds & remaining uncertainty decay",
      hasZoom: n > 4,
      readoutHtml: fmtReadout(focusIdx),
      legendHtml: `
        <span class="pc-legend-static"><span class="pc-dot" style="background:#38BDF8;"></span>${_esc(traj.team_a)} Win%</span>
        <span class="pc-legend-static"><span class="pc-dot" style="background:rgba(56,189,248,0.45);"></span>P10–90 / P25–75</span>
        <span class="pc-legend-static"><span class="pc-dot" style="background:#94A3B8;"></span>Rem ±SD</span>
        ${hasProj ? `<span class="pc-legend-static"><span class="pc-dot" style="background:#31CF8E;"></span>${_esc(traj.team_a)} Proj</span><span class="pc-legend-static"><span class="pc-dot" style="background:#FB7185;"></span>${_esc(traj.team_b)} Proj</span>` : ""}`,
    });

    const W = compact ? 360 : 740;
    const H = hasProj ? (compact ? 318 : 340) : (compact ? 218 : 240);
    const ml = compact ? 36 : 44;
    const mr = compact ? 34 : 42;
    const mt = 24;
    const mb = 28;
    const gap = hasProj ? 26 : 0;
    const totalInnerH = H - mt - mb - gap;
    const hTop = hasProj ? totalInnerH * 0.62 : totalInnerH;
    const topY0 = mt;
    const topY1 = mt + hTop;
    const botY0 = topY1 + gap;
    const botY1 = H - mb;
    const pw = W - ml - mr;
    const uid = ++_uid;
    const clipId = `pcTrajClip_${uid}`;

    const draw = () => {
      const iMin = view.u0 * Math.max(1, n - 1);
      const iMax = view.u1 * Math.max(1, n - 1);
      const visSpan = Math.max(1, iMax - iMin);
      const sx = (i) => ml + (n <= 1 ? pw / 2 : ((i - iMin) / visSpan) * pw);
      const sy = (pct) => topY1 - (_clamp(pct, 0, 100) / 100) * hTop;
      const maxSd = Math.max(5, ...pts.map((p) => Number(p.remaining_sd || 0))) * 1.15;
      const sySd = (sd) => topY1 - (_clamp(sd, 0, maxSd) / maxSd) * hTop;

      const p90 = pts.map((p, i) => [sx(i), sy(Number(p.win_prob_p90 ?? p.win_prob ?? 0) * 100)]);
      const p10 = [...pts].reverse().map((p, j) => [sx(n - 1 - j), sy(Number(p.win_prob_p10 ?? p.win_prob ?? 0) * 100)]);
      const p75 = pts.map((p, i) => [sx(i), sy(Number(p.win_prob_p75 ?? p.win_prob ?? 0) * 100)]);
      const p25 = [...pts].reverse().map((p, j) => [sx(n - 1 - j), sy(Number(p.win_prob_p25 ?? p.win_prob ?? 0) * 100)]);
      const wpCoords = pts.map((p, i) => [sx(i), sy(Number(p.win_prob || 0) * 100)]);

      const makeBand = (hi, lo) => `${_smoothSvgPath(hi)} L ${lo[0][0].toFixed(1)},${lo[0][1].toFixed(1)} ${_smoothSvgPath(lo).replace(/^M [^ ]+ [^ ]+/, "")} Z`;
      const barW = _clamp((pw / Math.max(1, visSpan + 1)) * 0.44, 10, 28);

      const bars = pts.map((p, i) => {
        const yT = sySd(Number(p.remaining_sd || 0));
        return `<rect x="${(sx(i) - barW / 2).toFixed(1)}" y="${yT.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(0, topY1 - yT).toFixed(1)}" fill="rgba(148,163,184,0.18)" stroke="rgba(148,163,184,0.38)" rx="2" />`;
      }).join("");

      const topGrid = [0, 25, 50, 75, 100].map((v) => `
        <line x1="${ml}" x2="${W - mr}" y1="${sy(v).toFixed(1)}" y2="${sy(v).toFixed(1)}" stroke="rgba(148,163,184,${v === 50 ? 0.30 : 0.08})" ${v === 50 ? 'stroke-dasharray="4 3"' : ""} />
        <text x="${ml - 5}" y="${(sy(v) + 3).toFixed(1)}" text-anchor="end" fill="#8FA3B8" font-size="9" class="mono">${v}%</text>
      `).join("");

      const sdTicks = [0, Math.round(maxSd / 2), Math.round(maxSd)].map((v) => `
        <text x="${W - mr + 5}" y="${(sySd(v) + 3).toFixed(1)}" text-anchor="start" fill="#8FA3B8" font-size="8.5" class="mono">±${v}</text>
      `).join("");

      let botHtml = "";
      if (hasProj) {
        const pVals = pts.flatMap((p) => [p.proj_a, p.proj_b]).map(Number).filter(Number.isFinite);
        const pMin = Math.floor((Math.min(...pVals) - 8) / 10) * 10;
        const pMax = Math.ceil((Math.max(...pVals) + 8) / 10) * 10;
        const syP = (v) => botY1 - ((v - pMin) / Math.max(10, pMax - pMin)) * (botY1 - botY0);
        const cA = pts.map((p, i) => [sx(i), syP(Number(p.proj_a || pMin))]);
        const cB = pts.map((p, i) => [sx(i), syP(Number(p.proj_b || pMin))]);
        const ptTicks = _niceTicks(pMin, pMax, 3);
        botHtml = `
          <text x="${ml}" y="${botY0 - 6}" fill="#8FA3B8" font-size="9" font-weight="700">PROJECTED SCORE (FPTS)</text>
          ${ptTicks.map((t) => `
            <line x1="${ml}" x2="${W - mr}" y1="${syP(t).toFixed(1)}" y2="${syP(t).toFixed(1)}" stroke="rgba(148,163,184,0.08)" />
            <text x="${ml - 5}" y="${(syP(t) + 3).toFixed(1)}" text-anchor="end" fill="#8FA3B8" font-size="9" class="mono">${_fmtTick(t, pMax - pMin)}</text>
          `).join("")}
          <g clip-path="url(#${clipId})">
            <path d="${_smoothSvgPath(cB)}" fill="none" stroke="#FB7185" stroke-width="2" stroke-dasharray="4 3" />
            <path d="${_smoothSvgPath(cA)}" fill="none" stroke="#31CF8E" stroke-width="2.4" />
            ${pts.map((p, i) => `
              <circle cx="${sx(i).toFixed(1)}" cy="${syP(Number(p.proj_b || pMin)).toFixed(1)}" r="${i === focusIdx ? 4 : 2.5}" fill="#FB7185" stroke="#0D141C" stroke-width="1" />
              <circle cx="${sx(i).toFixed(1)}" cy="${syP(Number(p.proj_a || pMin)).toFixed(1)}" r="${i === focusIdx ? 4.3 : 2.8}" fill="#31CF8E" stroke="#0D141C" stroke-width="1" />
            `).join("")}
          </g>
          <line x1="${ml}" x2="${W - mr}" y1="${botY1}" y2="${botY1}" stroke="#253445" stroke-width="1" />`;
      }

      const nowX = sx(nowIdx);
      const focusX = sx(focusIdx);
      const labelStep = compact && n > 6 && (iMax - iMin) > 4.5 ? 2 : 1;

      const callouts = [];
      [topPastIdx, topFutIdx].forEach((idx, k) => {
        if (idx < 0 || !pts[idx] || !pts[idx].highlight) return;
        if (idx < Math.floor(iMin) - 0.1 || idx > Math.ceil(iMax) + 0.1) return;
        const h = pts[idx].highlight;
        const last = shortPlayerSurname(h.player_name);
        const txt = h.is_past
          ? `${last} ${h.win_pct_delta >= 0 ? "+" : ""}${h.win_pct_delta.toFixed(1)}%`
          : `Peak: ${last} ±${h.win_pct_swing.toFixed(1)}%`;
        const cx = _clamp(sx(idx), ml + 42, W - mr - 42);
        const wy = sy(Number(pts[idx].win_prob || 0) * 100);
        const col = h.is_past ? (h.win_pct_delta >= 0 ? "#31CF8E" : "#FB7185") : "#F59E0B";
        let cy = wy > topY0 + hTop * 0.55 ? wy - 12 : wy + 16;
        if (callouts.some((c) => Math.abs(c.cx - cx) < 90 && Math.abs(c.cy - cy) < 16)) {
          cy = k === 1 ? Math.max(topY0 + 10, cy - 18) : Math.min(topY1 - 6, cy + 18);
        }
        callouts.push({ cx, cy, txt, col });
      });

      const xLabels = pts.map((p, i) => {
        if (i < iMin - 0.05 || i > iMax + 0.05) return "";
        const show = i === nowIdx || i === 0 || i === n - 1 || i % labelStep === 0;
        if (!show) return "";
        const lbl = compact ? String(p.label || "").replace(/\s+\d+\/\d+$/, "").slice(0, 5) : String(p.label || "");
        return `<text x="${sx(i).toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="${i === focusIdx ? "#38BDF8" : "#8FA3B8"}" font-size="9" font-weight="${i === focusIdx ? "800" : "500"}">${_esc(lbl)}</text>`;
      }).join("");

      const colHitW = Math.max(18, pw / Math.max(1, visSpan));
      parts.stage.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" class="pc-svg" role="img" aria-label="Matchup win probability trajectory">
          <defs><clipPath id="${clipId}"><rect x="${ml}" y="${topY0 - 6}" width="${pw}" height="${H - topY0 - mb + 8}" /></clipPath></defs>
          ${topGrid}
          ${sdTicks}
          <g clip-path="url(#${clipId})">
            <path d="${makeBand(p90, p10)}" fill="rgba(56,189,248,0.09)" />
            <path d="${makeBand(p75, p25)}" fill="rgba(56,189,248,0.22)" />
            ${bars}
            <line x1="${nowX.toFixed(1)}" x2="${nowX.toFixed(1)}" y1="${topY0}" y2="${hasProj ? botY1 : topY1}" stroke="rgba(244,247,250,0.34)" stroke-width="1.2" stroke-dasharray="4 3" />
            <line x1="${focusX.toFixed(1)}" x2="${focusX.toFixed(1)}" y1="${topY0}" y2="${hasProj ? botY1 : topY1}" stroke="#38BDF8" stroke-opacity="0.65" stroke-width="1.4" />
            <path d="${_smoothSvgPath(wpCoords)}" fill="none" stroke="#38BDF8" stroke-width="2.6" stroke-linecap="round" />
            ${pts.map((p, i) => {
              let dotCol = "#38BDF8";
              if (p.phase === "now") dotCol = "#F4F7FA";
              else if (p.highlight && p.highlight.is_past) dotCol = p.highlight.win_pct_delta >= 0 ? "#31CF8E" : "#FB7185";
              else if (p.highlight && i === topFutIdx) dotCol = "#F59E0B";
              return `<circle cx="${sx(i).toFixed(1)}" cy="${sy(Number(p.win_prob || 0) * 100).toFixed(1)}" r="${i === focusIdx ? 5.2 : (p.highlight ? 4.2 : 3.2)}" fill="${dotCol}" stroke="#0D141C" stroke-width="1.4" />`;
            }).join("")}
            ${callouts.map((c) => `<text x="${c.cx.toFixed(1)}" y="${c.cy.toFixed(1)}" text-anchor="middle" fill="${c.col}" stroke="#0D141C" stroke-width="3.5" paint-order="stroke" stroke-linejoin="round" font-size="9.5" font-weight="800">${_esc(c.txt)}</text>`).join("")}
          </g>
          ${botHtml}
          <line x1="${ml}" x2="${W - mr}" y1="${topY1}" y2="${topY1}" stroke="#253445" stroke-width="1" />
          ${xLabels}
          ${pts.map((_, i) => `<rect data-pc-day="${i}" x="${(sx(i) - colHitW / 2).toFixed(1)}" y="${topY0}" width="${colHitW.toFixed(1)}" height="${(hasProj ? botY1 : topY1) - topY0}" fill="transparent" style="cursor:pointer;" />`).join("")}
        </svg>`;

      parts.stage.querySelectorAll("[data-pc-day]").forEach((hit) => {
        const idx = Number(hit.dataset.pcDay);
        const pick = () => {
          if (idx === focusIdx) return;
          focusIdx = idx;
          if (parts.readout) parts.readout.innerHTML = fmtReadout(focusIdx);
          draw();
        };
        hit.addEventListener("pointerenter", (ev) => {
          if (ev.pointerType === "mouse" && !parts.stage.classList.contains("is-dragging")) pick();
        });
        hit.addEventListener("click", pick);
      });
    };

    _wireZoomAndPan(parts.stage, parts.zoomBar, view, { zoomY: false, minSpan: 0.3 }, draw);
    draw();
  }

  /* ── 6. History Multi-Series & Oracle vs Actual Trajectory ───────── */

  function plotHistoryTrajectory(elId, weeklyRows, metricKey, myTeamName) {
    const el = _resolveEl(elId);
    if (!el || !Array.isArray(weeklyRows) || !weeklyRows.length) return;
    const compact = isCompactPlot(el);

    let title = "";
    let yTitle = "";
    let revY = false;
    let labels = [];
    let series = [];
    let isOracle = false;

    if (metricKey === "oracle_vs_actual") {
      const sel = weeklyRows.filter((r) => r.manager === myTeamName && r.oracle_max_pts != null);
      if (!sel.length) {
        el.innerHTML = `<div class="muted" style="padding:28px;text-align:center;">Boxscore Oracle logs are available for 2025–26 &amp; 2026–27 seasons.</div>`;
        return;
      }
      isOracle = true;
      labels = sel.map((r) => r.period_label);
      title = `${myTeamName}: Actual vs Optimal Ceiling`;
      yTitle = "Weekly FPTS";
      if (sel.some((r) => r.roster_oracle_max_pts != null)) {
        series.push({
          name: "Full-Roster Max",
          color: "#60A5FA",
          dash: "3 3",
          width: 2.0,
          vals: sel.map((r) => (r.roster_oracle_max_pts != null ? Number(r.roster_oracle_max_pts) : null)),
        });
      }
      series.push(
        { name: "Starter Oracle Max", color: "#38BDF8", dash: "5 3", width: 2.3, vals: sel.map((r) => Number(r.oracle_max_pts)) },
        { name: "Actual Lock-In", color: "#31CF8E", width: 2.9, vals: sel.map((r) => Number(r.points)), shadeToPrev: true },
        { name: "Passive Baseline", color: "#8FA3B8", dash: "2 3", width: 1.9, vals: sel.map((r) => (r.passive_pts != null ? Number(r.passive_pts) : null)) },
      );
    } else {
      const metaMap = {
        cum_allplay_pct: ["Cumulative All-Play Win%", "All-Play %", false],
        cum_power_rank: ["Historical Power Rank (1 = Best)", "Rank", true],
        cum_opt_allplay_pct: ["Optimal-Locking All-Play Win%", "Opt AP %", false],
        cum_opt_power_rank: ["Optimal-Locking Rank (1 = Best)", "Opt Rank", true],
        points: ["Weekly FPTS Scored", "FPTS", false],
        full_slot_equiv: ["Normalized 9-Slot FPTS", "Norm FPTS", false],
        rolling_3wk_fpts: ["3-Week Rolling Avg FPTS", "3-Wk Avg", false],
      };
      [title, yTitle, revY] = metaMap[metricKey] || metaMap.cum_allplay_pct;
      const seenLbl = [];
      const lblSet = new Set();
      weeklyRows.forEach((r) => {
        if (!lblSet.has(r.period_label)) {
          lblSet.add(r.period_label);
          seenLbl.push(r.period_label);
        }
      });
      labels = seenLbl;
      const byMgr = new Map();
      weeklyRows.forEach((r) => {
        if (!byMgr.has(r.manager)) byMgr.set(r.manager, new Map());
        byMgr.get(r.manager).set(r.period_label, r[metricKey] != null ? Number(r[metricKey]) : null);
      });
      let idx = 0;
      byMgr.forEach((mMap, mgr) => {
        const isMe = mgr === myTeamName;
        series.push({
          name: mgr,
          isMe,
          color: isMe ? "#38BDF8" : PALETTE[(idx + 1) % PALETTE.length],
          width: isMe ? 3.2 : 1.7,
          vals: labels.map((lbl) => (mMap.has(lbl) ? mMap.get(lbl) : null)),
        });
        idx += 1;
      });
    }

    const n = labels.length;
    if (!n) return;
    let focusIdx = n - 1;
    let spotlightIdx = null;
    const view = { u0: 0, u1: 1, v0: 0, v1: 1 };

    const fmtReadout = (idx) => {
      const lbl = labels[idx] || "";
      const ranked = series
        .map((s, si) => ({ s, si, v: s.vals[idx] }))
        .filter((x) => x.v != null && Number.isFinite(x.v));
      if (!isOracle) {
        ranked.sort((a, b) => (revY ? a.v - b.v : b.v - a.v));
      }
      const shown = ranked.slice(0, 4).map(({ s, v }) => `<span class="pc-ro-item"><b style="color:${s.color};">${_esc(s.name)}</b> ${Number(v).toFixed(1)}</span>`);
      return `<span class="pc-ro-x">${_esc(lbl)}</span>` + (shown.length ? `<span class="pc-ro-sep">·</span>${shown.join(`<span class="pc-ro-sep">·</span>`)}` : "");
    };

    const legendHtml = series.map((s, i) => `
      <button type="button" class="pc-legend-chip active" data-pc-idx="${i}" aria-pressed="true">
        <span class="pc-dot" style="background:${s.color};"></span>
        <span>${_esc(s.name)}</span>
      </button>`).join("");

    const parts = _mountSvgChart(el, {
      title,
      subtitle: isOracle ? "Shaded gap shows Lock-In timing points left on table" : "Tap any manager pill below to spotlight their line",
      hasZoom: n > 4,
      readoutHtml: fmtReadout(focusIdx),
      legendHtml,
    });

    const W = compact ? 360 : 740;
    const H = compact ? 236 : 270;
    const ml = compact ? 38 : 48;
    const mr = 14;
    const mt = 20;
    const mb = 32;
    const pw = W - ml - mr;
    const ph = H - mt - mb;
    const uid = ++_uid;
    const clipId = `pcHistClip_${uid}`;

    const draw = () => {
      const iMin = view.u0 * Math.max(1, n - 1);
      const iMax = view.u1 * Math.max(1, n - 1);
      const visSpan = Math.max(1, iMax - iMin);
      const visVals = [];
      series.forEach((s) => {
        s.vals.forEach((v, i) => {
          if (i >= Math.floor(iMin) && i <= Math.ceil(iMax) && v != null && Number.isFinite(v)) visVals.push(v);
        });
      });
      const rawLo = visVals.length ? Math.min(...visVals) : 0;
      const rawHi = visVals.length ? Math.max(...visVals) : 100;
      const pad = Math.max(revY ? 0.4 : 2, (rawHi - rawLo) * 0.12);
      const yMin = revY ? Math.max(0.6, rawLo - pad) : rawLo - pad;
      const yMax = rawHi + pad;

      const sx = (i) => ml + (n <= 1 ? pw / 2 : ((i - iMin) / visSpan) * pw);
      const sy = (v) => {
        const t = (v - yMin) / Math.max(1e-6, yMax - yMin);
        return revY ? mt + t * ph : mt + ph - t * ph;
      };
      const yTicks = _niceTicks(yMin, yMax, 5);
      const grid = yTicks.map((t) => `
        <line x1="${ml}" x2="${W - mr}" y1="${sy(t).toFixed(1)}" y2="${sy(t).toFixed(1)}" stroke="rgba(148,163,184,0.09)" />
        <text x="${ml - 6}" y="${(sy(t) + 3.5).toFixed(1)}" text-anchor="end" fill="#8FA3B8" font-size="9.5" class="mono">${_fmtTick(t, yMax - yMin)}</text>
      `).join("");

      const pathsHtml = series.map((s, si) => {
        const dim = spotlightIdx != null ? spotlightIdx !== si : (!isOracle && !s.isMe && series.length > 5 && false);
        const op = dim ? "0.14" : (isOracle || s.isMe || spotlightIdx === si ? "1" : "0.72");
        const segs = [];
        let cur = [];
        s.vals.forEach((v, i) => {
          if (v != null && Number.isFinite(v)) cur.push([sx(i), sy(v), i]);
          else if (cur.length) { segs.push(cur); cur = []; }
        });
        if (cur.length) segs.push(cur);
        const dash = s.dash ? `stroke-dasharray="${s.dash}"` : "";

        let shadeHtml = "";
        if (s.shadeToPrev && si > 0) {
          const prev = series[si - 1];
          const hiPts = [];
          const loPts = [];
          s.vals.forEach((v, i) => {
            if (v != null && prev.vals[i] != null) {
              hiPts.push(`${sx(i).toFixed(1)},${sy(prev.vals[i]).toFixed(1)}`);
              loPts.unshift(`${sx(i).toFixed(1)},${sy(v).toFixed(1)}`);
            }
          });
          if (hiPts.length >= 2) {
            shadeHtml = `<polygon points="${hiPts.join(" ")} ${loPts.join(" ")}" fill="rgba(56,189,248,0.12)" />`;
          }
        }
        return `<g opacity="${op}">
          ${shadeHtml}
          ${segs.map((seg) => `<path d="${_smoothSvgPath(seg)}" fill="none" stroke="${s.color}" stroke-width="${spotlightIdx === si ? 3.2 : s.width}" ${dash} stroke-linecap="round" />`).join("")}
          ${n <= 24 ? segs.flat().map(([px, py, i]) => `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${i === focusIdx ? 4.4 : (s.isMe || isOracle ? 2.6 : 1.8)}" fill="${s.color}" stroke="#0D141C" stroke-width="1" />`).join("") : ""}
        </g>`;
      }).join("");

      const labelStep = Math.max(1, Math.ceil((visSpan + 1) / (compact ? 6 : 10)));
      const xLabels = labels.map((lbl, i) => {
        if (i < iMin - 0.1 || i > iMax + 0.1) return "";
        if (i !== 0 && i !== n - 1 && i % labelStep !== 0) return "";
        return `<text x="${sx(i).toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="${i === focusIdx ? "#38BDF8" : "#8FA3B8"}" font-size="9">${_esc(String(lbl).slice(0, 7))}</text>`;
      }).join("");

      const fx = sx(focusIdx);
      const colHitW = Math.max(14, pw / Math.max(1, visSpan));

      parts.stage.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" class="pc-svg" role="img" aria-label="${_esc(title)}">
          <defs><clipPath id="${clipId}"><rect x="${ml}" y="${mt - 4}" width="${pw}" height="${ph + 8}" /></clipPath></defs>
          ${grid}
          <g clip-path="url(#${clipId})">
            <line x1="${fx.toFixed(1)}" x2="${fx.toFixed(1)}" y1="${mt}" y2="${mt + ph}" stroke="rgba(244,247,250,0.28)" stroke-width="1.2" stroke-dasharray="3 3" />
            ${pathsHtml}
          </g>
          <line x1="${ml}" x2="${W - mr}" y1="${mt + ph}" y2="${mt + ph}" stroke="#253445" stroke-width="1" />
          ${xLabels}
          <text x="10" y="${mt + ph / 2}" text-anchor="middle" fill="#8FA3B8" font-size="9" transform="rotate(-90 10 ${mt + ph / 2})">${_esc(yTitle)}</text>
          ${labels.map((_, i) => `<rect data-pc-idx-hit="${i}" x="${(sx(i) - colHitW / 2).toFixed(1)}" y="${mt}" width="${colHitW.toFixed(1)}" height="${ph}" fill="transparent" style="cursor:pointer;" />`).join("")}
        </svg>`;

      parts.stage.querySelectorAll("[data-pc-idx-hit]").forEach((hit) => {
        const idx = Number(hit.dataset.pcIdxHit);
        const pick = () => {
          if (idx === focusIdx) return;
          focusIdx = idx;
          if (parts.readout) parts.readout.innerHTML = fmtReadout(focusIdx);
          draw();
        };
        hit.addEventListener("pointerenter", (ev) => {
          if (ev.pointerType === "mouse" && !parts.stage.classList.contains("is-dragging")) pick();
        });
        hit.addEventListener("click", pick);
      });
    };

    if (parts.legend) {
      parts.legend.querySelectorAll("[data-pc-idx]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.dataset.pcIdx);
          spotlightIdx = spotlightIdx === idx ? null : idx;
          parts.legend.querySelectorAll("[data-pc-idx]").forEach((b) => {
            const bi = Number(b.dataset.pcIdx);
            b.classList.toggle("active", spotlightIdx == null || spotlightIdx === bi);
            b.setAttribute("aria-pressed", spotlightIdx === bi ? "true" : "false");
          });
          draw();
        });
      });
    }

    _wireZoomAndPan(parts.stage, parts.zoomBar, view, { zoomY: false, minSpan: 0.25 }, draw);
    draw();
  }

  /* ── 7. Shared 2D Interactive Scatter Engine (History + Draft) ────── */

  function _renderScatterChart(el, cfg) {
    const compact = isCompactPlot(el);
    const allPts = (cfg.points || []).filter((p) => Number.isFinite(Number(p.x)) && Number.isFinite(Number(p.y)));
    if (!allPts.length) {
      el.innerHTML = `<div class="muted" style="padding:24px;text-align:center;">No plottable points available.</div>`;
      return;
    }

    const xs = allPts.map((p) => Number(p.x));
    const ys = allPts.map((p) => Number(p.y));
    const rawMinX = Math.min(...xs);
    const rawMaxX = Math.max(...xs);
    const rawMinY = Math.min(...ys);
    const rawMaxY = Math.max(...ys);
    const padX = Math.max(cfg.minPadX || 2, (rawMaxX - rawMinX) * 0.14);
    const padY = Math.max(cfg.minPadY || 1.5, (rawMaxY - rawMinY) * 0.16);
    const x0All = cfg.clampX ? Math.max(cfg.clampX[0], rawMinX - padX) : rawMinX - padX;
    const x1All = cfg.clampX ? Math.min(cfg.clampX[1], rawMaxX + padX) : rawMaxX + padX;
    const y0All = cfg.clampY ? Math.max(cfg.clampY[0], rawMinY - padY) : rawMinY - padY;
    const y1All = cfg.clampY ? Math.min(cfg.clampY[1], rawMaxY + padY) : rawMaxY + padY;
    const xSpan0 = Math.max(1e-3, x1All - x0All);
    const ySpan0 = Math.max(1e-3, y1All - y0All);

    const view = { u0: 0, u1: 1, v0: 0, v1: 1 };
    const hiddenCats = new Set();
    let activeIdx = null;

    const cats = Array.isArray(cfg.categories) ? cfg.categories : [];
    const legendHtml = cats.length
      ? cats.map((c) => `
          <button type="button" class="pc-legend-chip active" data-pc-cat="${_esc(c.key)}" aria-pressed="true">
            <span class="pc-dot" style="background:${c.color};"></span>
            <span>${_esc(c.label)}${c.count != null ? ` (${c.count})` : ""}</span>
          </button>`).join("")
      : (cfg.colorbarHtml || "");

    const defaultReadout = cfg.defaultReadout || "Tap or hover any dot for details";

    const parts = _mountSvgChart(el, {
      title: cfg.title,
      subtitle: cfg.subtitle,
      hasZoom: true,
      readoutHtml: defaultReadout,
      legendHtml,
      extraClass: "pc-scatter",
    });

    const W = compact ? 360 : 720;
    const H = compact ? 250 : 284;
    const ml = compact ? 38 : 48;
    const mr = 14;
    const mt = 18;
    const mb = 36;
    const pw = W - ml - mr;
    const ph = H - mt - mb;
    const uid = ++_uid;
    const clipId = `pcScatClip_${uid}`;

    const draw = () => {
      const xMin = x0All + view.u0 * xSpan0;
      const xMax = x0All + view.u1 * xSpan0;
      const yMin = y0All + view.v0 * ySpan0;
      const yMax = y0All + view.v1 * ySpan0;
      const sx = (v) => ml + ((v - xMin) / Math.max(1e-6, xMax - xMin)) * pw;
      const sy = (v) => mt + ph - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

      const xTicks = _niceTicks(xMin, xMax, compact ? 5 : 7);
      const yTicks = _niceTicks(yMin, yMax, 5);
      const grid = yTicks.map((t) => `
        <line x1="${ml}" x2="${W - mr}" y1="${sy(t).toFixed(1)}" y2="${sy(t).toFixed(1)}" stroke="rgba(148,163,184,0.09)" />
        <text x="${ml - 6}" y="${(sy(t) + 3.5).toFixed(1)}" text-anchor="end" fill="#8FA3B8" font-size="9.5" class="mono">${_fmtTick(t, yMax - yMin)}</text>
      `).join("") + xTicks.map((t) => `
        <line x1="${sx(t).toFixed(1)}" x2="${sx(t).toFixed(1)}" y1="${mt}" y2="${mt + ph}" stroke="rgba(148,163,184,0.08)" />
        <text x="${sx(t).toFixed(1)}" y="${H - 16}" text-anchor="middle" fill="#8FA3B8" font-size="9.5" class="mono">${_fmtTick(t, xMax - xMin)}</text>
      `).join("");

      const refLines = (cfg.refLines || []).map((rl) => {
        if (rl.type === "v") {
          const rx = sx(rl.val);
          return `<line x1="${rx.toFixed(1)}" x2="${rx.toFixed(1)}" y1="${mt}" y2="${mt + ph}" stroke="${rl.color || "#64748B"}" stroke-width="1.2" stroke-dasharray="4 3" />`;
        }
        if (rl.type === "h") {
          const ry = sy(rl.val);
          return `<line x1="${ml}" x2="${W - mr}" y1="${ry.toFixed(1)}" y2="${ry.toFixed(1)}" stroke="${rl.color || "#64748B"}" stroke-width="1.2" stroke-dasharray="4 3" />`;
        }
        if (rl.type === "diag") {
          return `<line x1="${sx(rl.x0).toFixed(1)}" y1="${sy(rl.y0).toFixed(1)}" x2="${sx(rl.x1).toFixed(1)}" y2="${sy(rl.y1).toFixed(1)}" stroke="${rl.color || "#64748B"}" stroke-width="1.2" stroke-dasharray="4 3" />`;
        }
        return "";
      }).join("");

      const curvePath = Array.isArray(cfg.lineCoords) && cfg.lineCoords.length >= 2
        ? `<path d="${_smoothSvgPath(cfg.lineCoords.map((p) => [sx(p.x), sy(p.y)]))}" fill="none" stroke="#38BDF8" stroke-width="2.2" stroke-dasharray="5 3" />`
        : "";

      const vis = allPts.map((p, i) => ({ p, i })).filter(({ p }) => !p.cat || !hiddenCats.has(p.cat));

      // Smart non-overlapping labels when <= 18 points
      const labelsHtml = cfg.showLabels
        ? (() => {
          const placed = [];
          return vis.map(({ p, i }) => {
            const cx = sx(p.x);
            const cy = sy(p.y);
            if (cx < ml - 4 || cx > W - mr + 4 || cy < mt - 4 || cy > mt + ph + 4) return "";
            const anchor = cx < ml + 58 ? "start" : (cx > W - mr - 58 ? "end" : "middle");
            const dx = anchor === "start" ? 7 : (anchor === "end" ? -7 : 0);
            let dy = cy < mt + 20 ? 13 : -8;
            if (placed.some((q) => Math.abs(q.x - cx) < 48 && Math.abs(q.y - (cy + dy)) < 11)) {
              dy = dy < 0 ? 14 : -10;
            }
            placed.push({ x: cx, y: cy + dy });
            return `<text x="${(cx + dx).toFixed(1)}" y="${(cy + dy).toFixed(1)}" text-anchor="${anchor}" fill="${activeIdx === i ? "#F4F7FA" : "#C5D2E0"}" stroke="#0D141C" stroke-width="3" paint-order="stroke" stroke-linejoin="round" font-size="${compact ? 8.5 : 9.5}" font-weight="${activeIdx === i ? "800" : "600"}">${_esc(String(p.shortLabel || p.label || "").slice(0, 14))}</text>`;
          }).join("");
        })()
        : "";

      const dotsHtml = vis.map(({ p, i }) => {
        const cx = sx(p.x);
        const cy = sy(p.y);
        const isSel = activeIdx === i;
        return `<circle data-pc-dot="${i}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isSel ? (p.r || 5) + 2.5 : (p.r || 4.8)}" fill="${p.color}" fill-opacity="${isSel ? "1" : "0.88"}" stroke="${isSel ? "#F4F7FA" : "#0D141C"}" stroke-width="${isSel ? "2" : "1.1"}" style="cursor:pointer;" />`;
      }).join("");

      parts.stage.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" class="pc-svg" role="img" aria-label="${_esc(cfg.title || "Scatter plot")}">
          <defs><clipPath id="${clipId}"><rect x="${ml}" y="${mt - 4}" width="${pw}" height="${ph + 8}" /></clipPath></defs>
          ${grid}
          <g clip-path="url(#${clipId})">
            ${refLines}
            ${curvePath}
            ${dotsHtml}
            ${labelsHtml}
          </g>
          <line x1="${ml}" x2="${W - mr}" y1="${mt + ph}" y2="${mt + ph}" stroke="#253445" stroke-width="1" />
          <text x="${(ml + W - mr) / 2}" y="${H - 3}" text-anchor="middle" fill="#8FA3B8" font-size="9.5">${_esc(cfg.xTitle || "")}</text>
          <text x="11" y="${mt + ph / 2}" text-anchor="middle" fill="#8FA3B8" font-size="9" transform="rotate(-90 11 ${mt + ph / 2})">${_esc(cfg.yTitle || "")}</text>
        </svg>`;

      parts.stage.querySelectorAll("[data-pc-dot]").forEach((dot) => {
        const idx = Number(dot.dataset.pcDot);
        const p = allPts[idx];
        const select = () => {
          activeIdx = idx;
          if (parts.readout && p) {
            parts.readout.innerHTML = cfg.formatPoint(p);
          }
          draw();
        };
        dot.addEventListener("pointerenter", (ev) => {
          if (ev.pointerType === "mouse" && !parts.stage.classList.contains("is-dragging")) select();
        });
        dot.addEventListener("click", (ev) => {
          ev.stopPropagation();
          select();
        });
      });
    };

    if (parts.legend && cats.length) {
      parts.legend.querySelectorAll("[data-pc-cat]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const cat = btn.dataset.pcCat;
          if (hiddenCats.has(cat)) hiddenCats.delete(cat);
          else if (cats.length - hiddenCats.size > 1) hiddenCats.add(cat);
          const on = !hiddenCats.has(cat);
          btn.classList.toggle("active", on);
          btn.setAttribute("aria-pressed", on ? "true" : "false");
          draw();
        });
      });
    }

    _wireZoomAndPan(parts.stage, parts.zoomBar, view, { zoomY: true, minSpan: 0.2 }, draw);
    draw();
  }

  function plotHistoryQuadrant(elId, sumRows, mode) {
    const el = _resolveEl(elId);
    if (!el || !Array.isArray(sumRows) || !sumRows.length) return;
    const hasLi = sumRows.some((r) => r.lockin_skill_pct != null);
    let rows = sumRows;
    let xKey;
    let yKey;
    let title;
    let xTitle;
    let yTitle;
    if (mode === "skill" && hasLi) {
      rows = sumRows.filter((r) => r.lockin_skill_pct != null && r.avg_oracle_max != null);
      xKey = "avg_oracle_max";
      yKey = "lockin_skill_pct";
      title = "Lock-In Skill % vs Roster Ceiling";
      xTitle = "Avg Theoretical Max (Ceiling)";
      yTitle = "Skill % Above Passive";
    } else {
      xKey = "std_fpts";
      yKey = "norm_weekly_fpts";
      title = "Scoring vs Volatility (SD)";
      xTitle = "Weekly Std Dev";
      yTitle = "Norm 9-Slot FPTS";
    }
    if (!rows.length) return;
    const xs = rows.map((r) => Number(r[xKey])).filter(Number.isFinite);
    const ys = rows.map((r) => Number(r[yKey])).filter(Number.isFinite);
    const meanX = xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
    const meanY = ys.reduce((a, b) => a + b, 0) / Math.max(1, ys.length);
    const apVals = rows.map((r) => Number(r.allplay_win_pct || 50));
    const apMin = Math.min(...apVals);
    const apMax = Math.max(...apVals, apMin + 1);

    _renderScatterChart(el, {
      title,
      subtitle: "Dashed lines = league averages · Tap a dot for Dossier",
      xTitle,
      yTitle,
      showLabels: true,
      refLines: [
        { type: "v", val: meanX },
        { type: "h", val: meanY },
      ],
      points: rows.map((r) => ({
        x: Number(r[xKey]),
        y: Number(r[yKey]),
        label: r.manager,
        shortLabel: r.manager,
        r: 6.2,
        color: _viridisColor((Number(r.allplay_win_pct || 50) - apMin) / Math.max(1, apMax - apMin)),
        raw: r,
      })),
      colorbarHtml: `<span class="pc-cbar-wrap"><span class="muted">AP%</span><span class="pc-cbar" style="background:linear-gradient(90deg,#440154,#31688E,#35B779,#FDE725);"></span><span class="mono">${apMin.toFixed(0)}–${apMax.toFixed(0)}%</span></span>`,
      formatPoint: (p) => {
        const r = p.raw;
        return `<b>${_esc(r.manager)}</b> · ${_esc(xTitle.split(" ")[0])} <b>${p.x.toFixed(1)}</b> · ${p.y.toFixed(1)} · AP <b>${Number(r.allplay_win_pct || 0).toFixed(1)}%</b> <button type="button" class="pc-inline-btn" data-dossier-manager="${_esc(r.manager)}">Dossier →</button>`;
      },
    });
  }

  function plotHistoryLuck(elId, sumRows) {
    const el = _resolveEl(elId);
    if (!el || !Array.isArray(sumRows) || !sumRows.length) return;
    const maxAbs = Math.max(1, ...sumRows.map((r) => Math.abs(Number(r.schedule_luck_wins || 0))));

    _renderScatterChart(el, {
      title: "Schedule Luck: H2H vs All-Play %",
      subtitle: "Above dashed line = lucky schedule · Below = unlucky",
      xTitle: "Round-Robin All-Play Win %",
      yTitle: "Actual H2H Win %",
      clampX: [-4, 104],
      clampY: [-4, 104],
      minPadX: 5,
      minPadY: 5,
      showLabels: true,
      refLines: [{ type: "diag", x0: 0, y0: 0, x1: 100, y1: 100 }],
      points: sumRows.map((r) => ({
        x: Number(r.allplay_win_pct),
        y: Number(r.h2h_win_pct),
        label: r.manager,
        shortLabel: r.manager,
        r: 6.2,
        color: _divergingColor(r.schedule_luck_wins, maxAbs),
        raw: r,
      })),
      colorbarHtml: `<span class="pc-cbar-wrap"><span class="muted">Unlucky</span><span class="pc-cbar" style="background:linear-gradient(90deg,#FB7185,#94A3B8,#31CF8E);"></span><span class="muted">Lucky</span></span>`,
      formatPoint: (p) => {
        const r = p.raw;
        const lk = Number(r.schedule_luck_wins || 0);
        const col = lk >= 0 ? "#31CF8E" : "#FB7185";
        return `<b>${_esc(r.manager)}</b> · AP ${p.x.toFixed(1)}% · H2H ${p.y.toFixed(1)}% · Luck <b style="color:${col};">${lk >= 0 ? "+" : ""}${lk.toFixed(2)} W</b> <button type="button" class="pc-inline-btn" data-dossier-manager="${_esc(r.manager)}">Dossier →</button>`;
      },
    });
  }

  /* ── 8. Pairwise Heatmap Matrix (Sticky Manager Col HTML Table) ───── */

  function plotHistoryHeatmap(elId, matrix) {
    const el = _resolveEl(elId);
    if (!el || !matrix || !Array.isArray(matrix.managers) || !matrix.managers.length) return;
    const mgrs = matrix.managers;
    const vals = matrix.values || [];

    const cellColor = (v) => {
      if (v === null || v === undefined || !Number.isFinite(Number(v))) return "#101923";
      const n = Number(v);
      return n >= 50
        ? _lerpHex("#1A2635", "#065F46", (n - 50) / 50)
        : _lerpHex("#1A2635", "#7F1D1D", (50 - n) / 50);
    };

    const head = `<tr><th class="pc-hm-corner">Row \\ Col</th>${mgrs.map((m, ci) => `<th data-hm-ch="${ci}" title="${_esc(m)}">${_esc(String(m).slice(0, 8))}</th>`).join("")}</tr>`;
    const body = mgrs.map((rm, ri) => {
      const rowVals = vals[ri] || [];
      return `<tr>
        <th class="pc-hm-row-hdr" data-hm-rh="${ri}">
          <button type="button" class="pc-hm-mgr-btn" data-dossier-manager="${_esc(rm)}">${_esc(String(rm).slice(0, 12))}</button>
        </th>
        ${mgrs.map((cm, ci) => {
          const v = rowVals[ci];
          const isDiag = ri === ci;
          const txt = isDiag || v == null ? "—" : `${Number(v).toFixed(0)}%`;
          return `<td class="pc-hm-cell mono ${isDiag ? "is-diag" : ""}" data-hm-r="${ri}" data-hm-c="${ci}" style="background:${isDiag ? "#0D141C" : cellColor(v)};">${txt}</td>`;
        }).join("")}
      </tr>`;
    }).join("");

    const parts = _mountSvgChart(el, {
      title: "Pairwise Round-Robin Win %",
      subtitle: "Row manager vs column manager · Scroll horizontally on mobile",
      readoutHtml: "Tap or hover any cell to compare two managers",
      svgHtml: `<div class="pc-heatmap-wrap"><table class="pc-heatmap"><thead>${head}</thead><tbody>${body}</tbody></table></div>`,
      legendHtml: `<span class="pc-cbar-wrap"><span class="muted">0%</span><span class="pc-cbar" style="background:linear-gradient(90deg,#7F1D1D,#1A2635,#065F46);"></span><span class="muted">100%</span></span>`,
    });

    const cells = parts.stage.querySelectorAll(".pc-hm-cell");
    const focusCell = (ri, ci) => {
      cells.forEach((c) => c.classList.toggle("is-hot", Number(c.dataset.hmR) === ri || Number(c.dataset.hmC) === ci));
      const v = (vals[ri] || [])[ci];
      const rm = mgrs[ri];
      const cm = mgrs[ci];
      if (!parts.readout) return;
      if (ri === ci || v == null) {
        parts.readout.innerHTML = `<b>${_esc(rm)}</b> (same team / no matchup)`;
      } else {
        const col = Number(v) >= 50 ? "#31CF8E" : "#FB7185";
        parts.readout.innerHTML = `<b>${_esc(rm)}</b> vs <b>${_esc(cm)}</b>: <b style="color:${col};">${Number(v).toFixed(1)}%</b> <button type="button" class="pc-inline-btn" data-dossier-manager="${_esc(rm)}">${_esc(rm)} Dossier →</button>`;
      }
    };
    cells.forEach((c) => {
      const ri = Number(c.dataset.hmR);
      const ci = Number(c.dataset.hmC);
      c.addEventListener("pointerenter", (ev) => {
        if (ev.pointerType === "mouse") focusCell(ri, ci);
      });
      c.addEventListener("click", () => focusCell(ri, ci));
    });
  }

  /* ── 9. Draft Quadrant (7 Verdicts) & Value Curve ────────────────── */

  function plotDraftQuadrant(elId, picks) {
    const el = _resolveEl(elId);
    if (!el || !Array.isArray(picks) || !picks.length) return;
    const rows = picks.filter((r) => r.healthy_surplus_wk != null && r.availability_pct != null);
    if (!rows.length) return;

    const counts = {};
    rows.forEach((r) => {
      const v = r.verdict || "Fair Value";
      counts[v] = (counts[v] || 0) + 1;
    });
    const present = Object.keys(counts);
    const ordered = [
      ...VERDICT_ORDER.filter((v) => present.includes(v)),
      ...present.filter((v) => !VERDICT_ORDER.includes(v)),
    ];

    _renderScatterChart(el, {
      title: "Injury vs Talent Quadrant",
      subtitle: "Tap verdict pills below to filter · 60% availability & 0 surplus lines",
      xTitle: "Availability (% Weeks Played)",
      yTitle: "Healthy Surplus (FPTS/wk)",
      categories: ordered.map((v) => ({
        key: v,
        label: v,
        color: VERDICT_COLORS[v] || "#38BDF8",
        count: counts[v],
      })),
      refLines: [
        { type: "v", val: 60 },
        { type: "h", val: 0 },
      ],
      points: rows.map((r) => {
        const v = r.verdict || "Fair Value";
        return {
          x: Number(r.availability_pct),
          y: Number(r.healthy_surplus_wk),
          cat: v,
          label: r.player_name,
          r: 4.9,
          color: VERDICT_COLORS[v] || "#38BDF8",
          raw: r,
        };
      }),
      defaultReadout: "Tap any dot to inspect pick verdict & healthy surplus",
      formatPoint: (p) => {
        const r = p.raw;
        const sgn = p.y >= 0 ? "+" : "";
        return `<b>${_esc(r.player_name)}</b> (#${r.pick_no}) · ${_esc(r.drafted_by)} · ${p.x.toFixed(0)}% avail · <b style="color:${p.color};">${sgn}${p.y.toFixed(1)}/wk</b> · ${_esc(r.verdict || "")}`;
      },
    });
  }

  function plotDraftCurve(elId, picks, lensMode, xAxisMode) {
    const el = _resolveEl(elId);
    if (!el || !Array.isArray(picks) || !picks.length) return;
    const xCol = xAxisMode === "pick" ? "pick_no" : "adp_std";
    const xLbl = xAxisMode === "pick" ? "Draft Pick #" : "Sleeper ADP";
    let yCol = "effective_total_fpts";
    let expCol = "expected_effective_total";
    let cCol = "combined_surplus_fpts";
    let yLbl = "Combined Effective FPTS";
    if (lensMode === "healthy") {
      yCol = "healthy_weekly_avg";
      expCol = "expected_healthy_weekly";
      cCol = "healthy_surplus_wk";
      yLbl = "Healthy Weekly Avg";
    } else if (lensMode === "raw") {
      yCol = "total_lockin_fpts";
      expCol = "expected_total_lockin";
      cCol = "raw_total_surplus_fpts";
      yLbl = "Raw Total Lock-In FPTS";
    }
    const pts = picks.filter((r) => r[xCol] != null && r[yCol] != null);
    if (!pts.length) return;
    const maxAbs = Math.max(1, ...pts.map((r) => Math.abs(Number(r[cCol] || 0))));
    const lineCoords = xCol === "pick_no"
      ? [...picks]
        .filter((r) => r.pick_no != null && r[expCol] != null)
        .sort((a, b) => Number(a.pick_no) - Number(b.pick_no))
        .map((r) => ({ x: Number(r.pick_no), y: Number(r[expCol]) }))
      : [];

    _renderScatterChart(el, {
      title: `${yLbl} vs ${xLbl}`,
      subtitle: lineCoords.length ? "Dashed cyan line = expected pick value curve" : "Dots colored by surplus vs expected",
      xTitle: xLbl,
      yTitle: yLbl,
      lineCoords,
      points: pts.map((r) => ({
        x: Number(r[xCol]),
        y: Number(r[yCol]),
        r: 4.8,
        color: _divergingColor(r[cCol], maxAbs),
        raw: r,
      })),
      colorbarHtml: `<span class="pc-cbar-wrap"><span class="muted">Miss</span><span class="pc-cbar" style="background:linear-gradient(90deg,#FB7185,#94A3B8,#31CF8E);"></span><span class="muted">Steal</span>${lineCoords.length ? `<span class="pc-legend-static" style="margin-left:8px;"><span class="pc-dash-swatch"></span>Expected Curve</span>` : ""}</span>`,
      formatPoint: (p) => {
        const r = p.raw;
        const surp = Number(r[cCol] || 0);
        const col = surp >= 0 ? "#31CF8E" : "#FB7185";
        return `<b>${_esc(r.player_name)}</b> (#${r.pick_no}) · ${_esc(r.drafted_by)} · ${p.y.toFixed(1)} · Surplus <b style="color:${col};">${surp >= 0 ? "+" : ""}${surp.toFixed(1)}</b>`;
      },
    });
  }

  /* ── 10. Feature Importance (Humanized Horizontal Signed Bars) ───── */

  function plotFeatureImportance(elId, featImp, opts = {}) {
    const el = _resolveEl(elId);
    if (!el || !Array.isArray(featImp) || !featImp.length) return;
    const sorted = [...featImp].sort((a, b) => Number(b.ridge_abs_beta || 0) - Number(a.ridge_abs_beta || 0));
    const maxAbs = Math.max(0.01, ...sorted.map((r) => Math.abs(Number(r.ridge_abs_beta || r.ridge_beta || 0))));
    const unit = opts.unit || "FPTS";
    const title = opts.title || "Stage 2 · Context FPTS Drivers (per 1-SD shift)";

    const rowsHtml = sorted.map((r, i) => {
      const signed = Number(r.ridge_beta ?? r.ridge_abs_beta ?? 0);
      const mag = Math.abs(Number(r.ridge_abs_beta ?? signed));
      const isPos = signed >= 0;
      const pct = _clamp((mag / maxAbs) * 100, 1.5, 100).toFixed(1);
      const lbl = _humanFeat(r.feature);
      return `
        <button type="button" class="pc-feat-row" data-pc-feat="${i}">
          <span class="pc-feat-name">${_esc(lbl)}</span>
          <span class="pc-feat-track"><span class="pc-feat-fill" style="width:${pct}%;background:${isPos ? "#31CF8E" : "#FB7185"};"></span></span>
          <span class="pc-feat-val mono" style="color:${isPos ? "#31CF8E" : "#FB7185"};">${isPos ? "+" : ""}${signed.toFixed(2)}</span>
        </button>`;
    }).join("");

    const parts = _mountSvgChart(el, {
      title,
      subtitle: `Effect per +1 SD shift (${unit})`,
      readoutHtml: "Tap or hover any feature for raw model variable name",
      svgHtml: `<div class="pc-feat-list">${rowsHtml}</div>`,
      legendHtml: `
        <span class="pc-legend-static"><span class="pc-dot" style="background:#31CF8E;"></span>Positive (+${_esc(unit)})</span>
        <span class="pc-legend-static"><span class="pc-dot" style="background:#FB7185;"></span>Negative (−${_esc(unit)})</span>`,
    });

    parts.stage.querySelectorAll("[data-pc-feat]").forEach((btn) => {
      const r = sorted[Number(btn.dataset.pcFeat)];
      const show = () => {
        const b = Number(r.ridge_beta ?? r.ridge_abs_beta ?? 0);
        const col = b >= 0 ? "#31CF8E" : "#FB7185";
        if (parts.readout) {
          parts.readout.innerHTML = `<b>${_esc(_humanFeat(r.feature))}</b> <span class="muted mono">(${_esc(r.feature)})</span> · <b style="color:${col};">${b >= 0 ? "+" : ""}${b.toFixed(3)} ${_esc(unit)}</b> per +1 SD`;
        }
      };
      btn.addEventListener("pointerenter", (ev) => {
        if (ev.pointerType === "mouse") show();
      });
      btn.addEventListener("click", show);
    });
  }

  /* ── 11. Player Cutoff Staircase & Compact Mini-Charts (Preserved) ─ */

  function _shortGameDay(dateStr, lbl) {
    if (dateStr && /^\d{4}-\d{2}-\d{2}/.test(String(dateStr))) {
      const p = String(dateStr).slice(0, 10).split("-").map(Number);
      const dt = new Date(Date.UTC(p[0], p[1] - 1, p[2]));
      return ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][dt.getUTCDay()];
    }
    const m = String(lbl || "").match(/^(\d{2}\/\d{2})/);
    return m ? m[1] : String(lbl || "").slice(0, 5);
  }

  function _shortGameOpp(lbl) {
    const s = String(lbl || "").replace(/\s*\[Cup\]/i, "").trim();
    const m = s.match(/(?:vs|@)\s+([A-Z]{2,4})/i);
    if (!m) return s.slice(0, 7);
    return `${/@/i.test(s) ? "@" : "vs"} ${m[1].toUpperCase()}`;
  }

  function buildStaircaseSvg(row, activePlayedIdx = 0, todayDate = "") {
    if (!row) return "";
    const played = Array.isArray(row.played_games) ? row.played_games : [];
    const rem = Array.isArray(row.rem_games_detail) ? row.rem_games_detail : [];
    const evCut = row.ev_cutoff != null && Number.isFinite(Number(row.ev_cutoff)) ? Number(row.ev_cutoff) : null;
    const winCut = row.win_opt_cutoff != null && Number.isFinite(Number(row.win_opt_cutoff)) ? Number(row.win_opt_cutoff) : evCut;
    const status = String(row.status || "").toUpperCase();
    const isLocked = Boolean(row.locked || status === "LOCKED_USER" || status === "LOCKED_EARLIER" || status === "FINAL");

    const games = [];
    played.forEach((pg, idx) => {
      const isLastPlayed = idx === played.length - 1;
      let cut = null;
      if (!isLocked && rem.length > 0) {
        if (isLastPlayed && status === "PLAYED_OPEN") cut = winCut != null ? winCut : evCut;
        else if (evCut != null) cut = evCut;
        else if (rem[0] && rem[0].ev_cutoff != null) cut = Number(rem[0].ev_cutoff);
      }
      games.push({
        kind: "played",
        playedIdx: idx,
        lbl: _shortGameDay(pg.date, pg.label),
        rawLabel: String(pg.label || ""),
        opp: _shortGameOpp(pg.label),
        score: Number(pg.fpts ?? 0),
        proj: null,
        cut,
        isTonight: false,
      });
    });

    rem.forEach((rg, idx) => {
      const cutRaw = (!isLocked && rg.ev_cutoff != null && Number.isFinite(Number(rg.ev_cutoff))) ? Number(rg.ev_cutoff) : null;
      games.push({
        kind: "rem",
        playedIdx: -1,
        lbl: _shortGameDay(rg.date, rg.label),
        rawLabel: String(rg.label || ""),
        opp: _shortGameOpp(rg.label),
        score: null,
        proj: Number(rg.mu ?? 0),
        cut: idx === rem.length - 1 ? null : cutRaw,
        isTonight: Boolean(todayDate && rg.date && String(rg.date).slice(0, 10) === String(todayDate).slice(0, 10)),
      });
    });

    if (!games.length) return "";

    const n = games.length;
    const W = 340;
    const H = 152;
    const pL = 10;
    const pR = 10;
    const pT = 26;
    const pB = 34;
    const plotW = W - pL - pR;
    const plotH = H - pT - pB;
    const colW = plotW / n;
    const baseLineY = pT + plotH;
    const barWidth = Math.min(44, colW * 0.56);

    if (isLocked) {
      const lockedLbl = String(row.locked_game_label || "").trim();
      const lockedScore = row.locked_score != null && Number.isFinite(Number(row.locked_score)) ? Number(row.locked_score) : null;
      const curScore = row.current_score != null && Number.isFinite(Number(row.current_score)) ? Number(row.current_score) : null;
      let lockedPlayedIdx = -1;
      if (played.length > 0) {
        if (lockedLbl && lockedScore != null) {
          lockedPlayedIdx = played.findIndex((pg) => {
            const pLbl = String(pg.label || "").trim();
            const labelMatch = pLbl === lockedLbl || pLbl.includes(lockedLbl) || lockedLbl.includes(pLbl);
            return labelMatch && Math.abs(Number(pg.fpts ?? 0) - lockedScore) <= 0.15;
          });
        }
        if (lockedPlayedIdx < 0 && lockedScore != null) {
          lockedPlayedIdx = played.findIndex((pg) => Math.abs(Number(pg.fpts ?? 0) - lockedScore) <= 0.15);
        }
        if (lockedPlayedIdx < 0 && curScore != null) {
          lockedPlayedIdx = played.findIndex((pg) => Math.abs(Number(pg.fpts ?? 0) - curScore) <= 0.15);
        }
        if (lockedPlayedIdx < 0) {
          lockedPlayedIdx = (activePlayedIdx >= 0 && activePlayedIdx < played.length) ? activePlayedIdx : (played.length - 1);
        }
      }

      const lockedGame = lockedPlayedIdx >= 0 ? played[lockedPlayedIdx] : null;
      const bankedVal = lockedGame ? Number(lockedGame.fpts ?? 0) : (lockedScore != null ? lockedScore : curScore);
      const vals = games.map((g) => (g.score != null ? g.score : g.proj));
      const maxVal = Math.max(...vals, bankedVal || 0, 12) * 1.22;
      const yOf = (v) => pT + plotH - (Math.max(0, v) / maxVal) * plotH;
      const hatchId = `ck-skip-hatch-${++_uid}`;
      const pillH = 15;
      const pillY = baseLineY - 12;
      const pillTop = pillY - pillH / 2;

      const refLineHtml = bankedVal != null && bankedVal > 0
        ? `<line x1="${pL}" x2="${W - pR}" y1="${yOf(bankedVal).toFixed(1)}" y2="${yOf(bankedVal).toFixed(1)}" stroke="rgba(49, 207, 142, 0.42)" stroke-width="1.25" stroke-dasharray="4 3" />`
        : "";

      const barsHtml = games.map((g, i) => {
        const x0 = pL + i * colW;
        const cx = x0 + colW / 2;
        const bx = cx - barWidth / 2;
        const isDone = g.kind === "played";
        const isLockedBar = isDone && g.playedIdx === lockedPlayedIdx;
        const v = g.score != null ? g.score : g.proj;
        const by = yOf(v);
        const bh = Math.max(8, baseLineY - by);
        const scoreY = (by <= pillTop - 2) ? Math.max(13, by - 5.5) : Math.max(13, pillTop - 6);

        if (isLockedBar) {
          const pw = Math.min(colW - 4, 56);
          const px = cx - pw / 2;
          const py = pillY - pillH / 2;
          const showLockIcon = pw >= 50;
          const txtX = showLockIcon ? cx + 4.5 : cx;
          const lockIconSvg = showLockIcon
            ? `<path d="M${(px + 6.5).toFixed(1)} ${(pillY - 0.8).toFixed(1)}h5a0.8 0.8 0 0 1 0.8 0.8v3a0.8 0.8 0 0 1 -0.8 0.8h-5a0.8 0.8 0 0 1 -0.8 -0.8v-3a0.8 0.8 0 0 1 0.8 -0.8z M${(px + 7.4).toFixed(1)} ${(pillY - 0.8).toFixed(1)}v-1.3a1.6 1.6 0 0 1 3.2 0v1.3" fill="none" stroke="#6EE7B7" stroke-width="1.05" stroke-linecap="round" stroke-linejoin="round" />`
            : "";
          return `
            <g>
              <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barWidth.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="#25B87A" fill-opacity="0.94" stroke="#86EFAC" stroke-width="1.6" />
              <text x="${cx.toFixed(1)}" y="${scoreY.toFixed(1)}" text-anchor="middle" fill="#4ADE80" font-size="11" font-weight="800" class="mono">${v.toFixed(1)}</text>
              <rect x="${px.toFixed(1)}" y="${py.toFixed(1)}" width="${pw.toFixed(1)}" height="${pillH}" rx="4" fill="#071D15" stroke="#31CF8E" stroke-width="1.05" />
              ${lockIconSvg}
              <text x="${txtX.toFixed(1)}" y="${(pillY + 2.9).toFixed(1)}" text-anchor="middle" fill="#6EE7B7" font-size="${showLockIcon ? "7.8" : "7.4"}" font-weight="800" letter-spacing="0.04em" class="mono">LOCKED</text>
              <text x="${cx.toFixed(1)}" y="${(baseLineY + 14).toFixed(1)}" text-anchor="middle" fill="#34D399" font-size="10.5" font-weight="800">${_esc(g.lbl)}</text>
              <text x="${cx.toFixed(1)}" y="${(baseLineY + 26).toFixed(1)}" text-anchor="middle" fill="#94A3B8" font-size="9.5">${_esc(g.opp)}</text>
            </g>`;
        }

        if (isDone) {
          const isEarlier = lockedPlayedIdx >= 0 && g.playedIdx < lockedPlayedIdx;
          const tagLbl = isEarlier ? (colW >= 58 ? "PASSED" : "PASS") : "SKIP";
          const pw = Math.min(colW - 6, tagLbl.length >= 6 ? 44 : 36);
          const px = cx - pw / 2;
          const py = pillY - pillH / 2;
          return `
            <g opacity="0.82">
              <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barWidth.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="#1D2B3A" fill-opacity="0.65" stroke="#33485E" stroke-width="1" />
              <text x="${cx.toFixed(1)}" y="${scoreY.toFixed(1)}" text-anchor="middle" fill="#94A3B8" font-size="10" font-weight="600" class="mono">${v.toFixed(1)}</text>
              <rect x="${px.toFixed(1)}" y="${py.toFixed(1)}" width="${pw.toFixed(1)}" height="${pillH}" rx="4" fill="#0C141E" stroke="#2B3D51" stroke-width="0.95" />
              <text x="${cx.toFixed(1)}" y="${(pillY + 2.8).toFixed(1)}" text-anchor="middle" fill="#7D93AA" font-size="7.6" font-weight="700" letter-spacing="0.04em" class="mono">${tagLbl}</text>
              <text x="${cx.toFixed(1)}" y="${(baseLineY + 14).toFixed(1)}" text-anchor="middle" fill="#7D93AA" font-size="10.2" font-weight="600">${_esc(g.lbl)}</text>
              <text x="${cx.toFixed(1)}" y="${(baseLineY + 26).toFixed(1)}" text-anchor="middle" fill="#5A7088" font-size="9.5">${_esc(g.opp)}</text>
            </g>`;
        }

        const skipLbl = colW >= 62 ? "SKIPPED" : "SKIP";
        const pw = Math.min(colW - 4, skipLbl.length >= 7 ? 50 : 38);
        const px = cx - pw / 2;
        const py = pillY - pillH / 2;
        return `
          <g>
            <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barWidth.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="url(#${hatchId})" stroke="#364B63" stroke-width="1.2" stroke-dasharray="3 2.5" />
            <text x="${cx.toFixed(1)}" y="${scoreY.toFixed(1)}" text-anchor="middle" fill="#64748B" font-size="10" font-weight="600" class="mono">${v.toFixed(0)}</text>
            <rect x="${px.toFixed(1)}" y="${py.toFixed(1)}" width="${pw.toFixed(1)}" height="${pillH}" rx="4" fill="#0B121B" stroke="#2A3B4E" stroke-width="0.95" stroke-dasharray="2 1.5" />
            <text x="${cx.toFixed(1)}" y="${(pillY + 2.8).toFixed(1)}" text-anchor="middle" fill="#64748B" font-size="7.6" font-weight="700" letter-spacing="0.04em" class="mono">${skipLbl}</text>
            <text x="${cx.toFixed(1)}" y="${(baseLineY + 14).toFixed(1)}" text-anchor="middle" fill="#64748B" font-size="10.2" font-weight="600">${_esc(g.lbl)}</text>
            <text x="${cx.toFixed(1)}" y="${(baseLineY + 26).toFixed(1)}" text-anchor="middle" fill="#475569" font-size="9.5">${_esc(g.opp)}</text>
          </g>`;
      }).join("");

      return `
        <svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block;" role="img" aria-label="Week schedule showing locked score and skipped remaining games">
          <defs>
            <pattern id="${hatchId}" width="6" height="6" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">
              <rect width="6" height="6" fill="#0E1722" fill-opacity="0.72" />
              <line x1="0" y1="0" x2="0" y2="6" stroke="#22354A" stroke-width="1.6" />
            </pattern>
          </defs>
          <line x1="${pL}" x2="${W - pR}" y1="${baseLineY}" y2="${baseLineY}" stroke="#253445" stroke-width="1" />
          ${refLineHtml}
          ${barsHtml}
        </svg>`;
    }

    let prevNonNull = null;
    for (let i = games.length - 1; i >= 0; i--) {
      if (games[i].cut != null) {
        if (prevNonNull != null && games[i].cut < prevNonNull) games[i].cut = prevNonNull;
        prevNonNull = games[i].cut;
      }
    }

    const vals = games.map((g) => (g.score != null ? g.score : g.proj));
    const cuts = games.map((g) => g.cut).filter((c) => c != null && Number.isFinite(c));
    const maxVal = Math.max(...vals, ...cuts, 12) * 1.18;
    const yOf = (v) => pT + plotH - (Math.max(0, v) / maxVal) * plotH;

    // Precompute step Y coordinates clamped inside [pT + 6, baseLineY - 11]
    const steps = games.map((g, i) => {
      const x0 = pL + i * colW;
      const x1 = x0 + colW;
      const isFinal = g.cut == null && i === games.length - 1;
      const hasStep = g.cut != null || isFinal;
      const rawY = isFinal ? (baseLineY - 13) : (g.cut != null ? yOf(g.cut) : (baseLineY - 13));
      const yStep = _clamp(rawY, pT + 6, baseLineY - 11);
      return { x0, x1, cx: x0 + colW / 2, isFinal, hasStep, yStep, cut: g.cut };
    });

    // Split solid amber line (numeric cutoffs) and soft dashed line (FINAL connector + segment)
    let solidStepPath = "";
    let dashedStepPath = "";
    let hasSolid = false;
    steps.forEach((st, i) => {
      if (!st.hasStep) return;
      if (!st.isFinal) {
        if (!hasSolid) {
          solidStepPath = `M ${st.x0.toFixed(1)} ${st.yStep.toFixed(1)} L ${st.x1.toFixed(1)} ${st.yStep.toFixed(1)}`;
          hasSolid = true;
        } else {
          solidStepPath += ` L ${st.x0.toFixed(1)} ${st.yStep.toFixed(1)} L ${st.x1.toFixed(1)} ${st.yStep.toFixed(1)}`;
        }
      } else {
        const prev = i > 0 ? steps[i - 1] : null;
        if (prev && prev.hasStep && !prev.isFinal) {
          dashedStepPath += ` M ${prev.x1.toFixed(1)} ${prev.yStep.toFixed(1)} L ${st.x0.toFixed(1)} ${st.yStep.toFixed(1)} L ${st.x1.toFixed(1)} ${st.yStep.toFixed(1)}`;
        } else {
          dashedStepPath += ` M ${st.x0.toFixed(1)} ${st.yStep.toFixed(1)} L ${st.x1.toFixed(1)} ${st.yStep.toFixed(1)}`;
        }
      }
    });

    const pillH = 15;
    const finalPillH = 14;

    const barsHtml = games.map((g, i) => {
      const st = steps[i];
      const isDone = g.kind === "played";
      const isPicked = isDone && g.playedIdx === activePlayedIdx;
      const v = g.score != null ? g.score : g.proj;
      const cx = st.cx;
      const bx = cx - barWidth / 2;
      const by = yOf(v);
      const bh = Math.max(8, baseLineY - by);
      const beatCut = isDone && (g.cut == null || v >= g.cut);
      const fill = isDone ? (beatCut ? "#2EC988" : "#E89A1E") : (g.isTonight ? "#38BDF8" : "#1B2A3B");
      const fillOp = isDone ? (beatCut ? "0.90" : "0.88") : (g.isTonight ? "0.86" : "1");
      const stroke = isPicked ? "#F4F7FA" : (!isDone && !g.isTonight ? "#2F445C" : "none");
      const strokeW = isPicked ? "1.7" : (!isDone && !g.isTonight ? "1" : "0");
      const cls = isDone ? "ck-stair-hit" : "";
      const dataAttr = isDone
        ? `data-pick-game="${g.playedIdx}" role="button" tabindex="0" aria-label="Select ${_esc(g.lbl)} ${_esc(g.opp)} ${v.toFixed(1)} points"`
        : "";

      const activePillH = st.isFinal ? finalPillH : pillH;
      const pillTop = st.yStep - activePillH / 2;
      const pillBot = st.yStep + activePillH / 2;

      let scoreY;
      let scoreFill;
      if (!st.hasStep) {
        scoreY = Math.max(12, by - 6);
        scoreFill = isDone ? "#31CF8E" : (g.isTonight ? "#7DD3FC" : "#E2E8F0");
      } else if (by <= pillTop - 3) {
        // Rule A: Bar clears cleanly above cutoff pill
        scoreY = Math.max(12, by - 6);
        scoreFill = isDone ? "#31CF8E" : (g.isTonight ? "#7DD3FC" : "#E2E8F0");
      } else if (by >= pillBot + 15) {
        // Rule B: Bar sits clearly below cutoff pill
        scoreY = by - 5;
        scoreFill = isDone ? "#FBBF24" : (g.isTonight ? "#7DD3FC" : "#C5D2E0");
      } else if (baseLineY - pillBot >= 17) {
        // Rule C (inside lower unobstructed region): hugs/overlaps cutoff pill
        scoreY = Math.min(baseLineY - 6, ((Math.max(by, pillBot) + baseLineY) / 2) + 3.5);
        scoreFill = (isDone || g.isTonight) ? "#07130E" : "#DCE6F2";
      } else {
        // Rule C (fallback when pill hugs baseline)
        scoreY = Math.max(12, Math.min(by, pillTop) - 5);
        scoreFill = "#E2E8F0";
      }

      return `
        <g class="${cls}" ${dataAttr}>
          <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barWidth.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="${fill}" fill-opacity="${fillOp}" stroke="${stroke}" stroke-width="${strokeW}" />
          <text x="${cx.toFixed(1)}" y="${scoreY.toFixed(1)}" text-anchor="middle" fill="${scoreFill}" font-size="10.5" font-weight="700" class="mono">${v.toFixed(g.score != null ? 1 : 0)}</text>
          <text x="${cx.toFixed(1)}" y="${(baseLineY + 14).toFixed(1)}" text-anchor="middle" fill="${isPicked ? "#38BDF8" : "#C5D2E0"}" font-size="10.5" font-weight="${isPicked ? "800" : "600"}">${_esc(g.lbl)}${isPicked ? " ·" : ""}</text>
          <text x="${cx.toFixed(1)}" y="${(baseLineY + 26).toFixed(1)}" text-anchor="middle" fill="#8FA3B8" font-size="9.5">${_esc(g.opp)}</text>
        </g>`;
    }).join("");

    const stepLinesHtml = `${solidStepPath ? `<path d="${solidStepPath}" fill="none" stroke="#F59E0B" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />` : ""}${dashedStepPath ? `<path d="${dashedStepPath.trim()}" fill="none" stroke="rgba(245,158,11,0.42)" stroke-width="1.6" stroke-dasharray="3 2.5" stroke-linejoin="round" stroke-linecap="round" />` : ""}`;

    const pillsHtml = steps.map((st) => {
      if (!st.hasStep) return "";
      if (st.isFinal) {
        const pw = Math.min(colW - 6, 40);
        const px = st.cx - pw / 2;
        const py = st.yStep - finalPillH / 2;
        return `
          <rect x="${px.toFixed(1)}" y="${py.toFixed(1)}" width="${pw.toFixed(1)}" height="${finalPillH}" rx="4" fill="#101923" stroke="#364B63" stroke-width="1" />
          <text x="${st.cx.toFixed(1)}" y="${(st.yStep + 3.0).toFixed(1)}" text-anchor="middle" fill="#C5D2E0" font-size="8.5" font-weight="700" letter-spacing="0.06em" class="mono">FINAL</text>`;
      }
      const pw = Math.min(colW - 6, 36);
      const px = st.cx - pw / 2;
      const py = st.yStep - pillH / 2;
      return `
        <rect x="${px.toFixed(1)}" y="${py.toFixed(1)}" width="${pw.toFixed(1)}" height="${pillH}" rx="4" fill="#0B121A" stroke="#F59E0B" stroke-opacity="0.82" stroke-width="1" />
        <text x="${st.cx.toFixed(1)}" y="${(st.yStep + 3.3).toFixed(1)}" text-anchor="middle" fill="#FCD34D" font-size="9.5" font-weight="700" class="mono">${st.cut.toFixed(1)}</text>`;
    }).join("");

    return `
      <svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block;" role="img" aria-label="Game scores against descending DP lock cutoff staircase">
        <line x1="${pL}" x2="${W - pR}" y1="${baseLineY}" y2="${baseLineY}" stroke="#253445" stroke-width="1" />
        ${barsHtml}
        ${stepLinesHtml}
        ${pillsHtml}
      </svg>`;
  }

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
    const uid = ++_uid;
    const W = 360;
    const H = 148;
    const pL = 34;
    const pR = 14;
    const pT = 18;
    const pB = 22;
    const xOf = (i) => pL + (i / (pts.length - 1)) * (W - pL - pR);
    const wpPct = (p) => _clamp(Number(p.win_prob ?? 0.5) * 100, 0, 100);
    const loPct = (p) => _clamp(Number(p.win_prob_p10 ?? p.win_prob ?? 0.5) * 100, 0, 100);
    const hiPct = (p) => _clamp(Number(p.win_prob_p90 ?? p.win_prob ?? 0.5) * 100, 0, 100);

    const allVals = pts.flatMap((p) => [wpPct(p), loPct(p), hiPct(p)]);
    const minRaw = Math.min(...allVals);
    const maxRaw = Math.max(...allVals);
    const yMin = minRaw >= 48 ? 45 : (minRaw >= 20 ? 15 : 0);
    const yMax = maxRaw <= 52 ? 55 : 100;
    const yOf = (v) => pT + (1 - (_clamp(v, yMin, yMax) - yMin) / Math.max(10, yMax - yMin)) * (H - pT - pB);

    const lineCoords = pts.map((p, i) => [xOf(i), yOf(wpPct(p))]);
    const smoothLine = _smoothSvgPath(lineCoords);
    const upperCoords = pts.map((p, i) => [xOf(i), yOf(hiPct(p))]);
    const lowerCoords = [...pts].reverse().map((p, j) => [xOf(pts.length - 1 - j), yOf(loPct(p))]);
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
            + (showLbl ? `<text x="${xOf(i).toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="${isNow ? "#38BDF8" : "#8FA3B8"}" font-size="9.5" font-weight="${isNow ? "800" : "500"}">${_esc(lblTxt)}</text>` : "")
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
    const uid = ++_uid;
    const minX = Math.floor(Math.min(...allSamples) / 10) * 10 - 5;
    const maxX = Math.ceil(Math.max(...allSamples) / 10) * 10 + 5;
    const cMy = computeDensityCurve(data.my.draws, minX, maxX, 80);
    const cOpp = computeDensityCurve(data.opp.draws, minX, maxX, 80);
    const maxY = Math.max(0.5, ...cMy.y, ...cOpp.y) * 1.14;
    const W = 360;
    const H = 138;
    const pL = 14;
    const pR = 14;
    const pT = 18;
    const pB = 22;
    const sx = (v) => pL + ((v - minX) / Math.max(1, maxX - minX)) * (W - pL - pR);
    const sy = (v) => pT + (H - pT - pB) - (v / maxY) * (H - pT - pB);
    const makePath = (c) => {
      const coords = c.x.map((xv, i) => [sx(xv), sy(c.y[i])]);
      const line = _smoothSvgPath(coords);
      return { line, area: `${line} L ${sx(c.x[c.x.length - 1]).toFixed(1)},${H - pB} L ${sx(c.x[0]).toFixed(1)},${H - pB} Z` };
    };
    const pMy = makePath(cMy);
    const pOpp = makePath(cOpp);
    const myCol = isSimMode ? "#3B82F6" : "#31CF8E";
    const myMean = Number(data.my.mean || 0);
    const oppMean = Number(data.opp.mean || 0);
    const ticks = Array.from({ length: 5 }, (_, i) => minX + (i / 4) * (maxX - minX));
    const oppX = _clamp(sx(oppMean), pL + 28, W - pR - 28);
    let myX = _clamp(sx(myMean), pL + 28, W - pR - 28);
    let oppY = pT - 5;
    let myY = pT - 5;
    if (Math.abs(oppX - myX) < 54) {
      if (myMean >= oppMean) myY = pT + 7;
      else oppY = pT + 7;
    }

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
        <text x="${oppX.toFixed(1)}" y="${oppY}" text-anchor="middle" fill="#FB7185" stroke="#0D141C" stroke-width="3" paint-order="stroke" font-size="9.5" font-weight="800" class="mono">OPP ${oppMean.toFixed(0)}</text>
        <text x="${myX.toFixed(1)}" y="${myY}" text-anchor="middle" fill="${myCol}" stroke="#0D141C" stroke-width="3" paint-order="stroke" font-size="9.5" font-weight="800" class="mono">YOU ${myMean.toFixed(0)}</text>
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
    resizeAll: function () {},
  };
})(window);
