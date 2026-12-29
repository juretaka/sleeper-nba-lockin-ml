/* Smart Auto-Sizing Interactive Table Engine for Sleeper Lock-In Pro */
(function (global) {
  "use strict";

  const _measureCanvas = document.createElement("canvas");
  const _ctx = _measureCanvas.getContext("2d");

  function measureTextPx(str, font) {
    if (!_ctx) return String(str || "").length * 7.5;
    _ctx.font = font;
    return _ctx.measureText(String(str || "")).width;
  }

  function escapeHtml(v) {
    return String(v ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  const GRADE_ORDER = {
    "A+": 13, "A": 12, "A-": 11,
    "B+": 10, "B": 9, "B-": 8,
    "C+": 7, "C": 6, "C-": 5,
    "D+": 4, "D": 3, "D-": 2,
    "F": 1,
  };

  function toSortKey(val, col) {
    if (val === null || val === undefined || val === "") return null;
    if (typeof val === "number") return Number.isFinite(val) ? val : null;
    if (typeof val === "boolean") return val ? 1 : 0;
    const s = String(val).trim();
    if (s === "" || s === "-" || s === "—" || s === "N/A") return null;

    if (col && col.sortType === "round_pick") {
      const parts = s.split(".");
      if (parts.length === 2) {
        const r = Number(parts[0]), p = Number(parts[1]);
        if (Number.isFinite(r) && Number.isFinite(p)) return r * 1000 + p;
      }
    }
    if (col && col.sortType === "grade") {
      const upper = s.toUpperCase();
      if (GRADE_ORDER[upper] !== undefined) return GRADE_ORDER[upper];
    }
    if (col && col.sortType === "record") {
      const m = s.match(/^(\d+)-(\d+)/);
      if (m) return Number(m[1]) * 1000 - Number(m[2]);
    }
    if (/^[+-]?\d+(\.\d+)?%?$/.test(s)) {
      const n = parseFloat(s.replace("%", ""));
      if (Number.isFinite(n)) return n;
    }
    return s.toLowerCase();
  }

  function compareVals(a, b, asc, col) {
    const ka = toSortKey(a, col);
    const kb = toSortKey(b, col);
    if (ka === null && kb === null) return 0;
    if (ka === null) return 1; // nulls always last
    if (kb === null) return -1;
    let cmp = 0;
    if (typeof ka === "number" && typeof kb === "number") {
      cmp = ka - kb;
    } else {
      cmp = String(ka).localeCompare(String(kb));
    }
    return asc ? cmp : -cmp;
  }

  function formatCellValue(val, col, row) {
    if (col.format) return col.format(val, row);
    if (val === null || val === undefined || val === "") return "—";
    if (col.type === "pct") {
      const n = Number(val);
      if (!Number.isFinite(n)) return "—";
      const d = col.decimals ?? 1;
      const clean = Math.abs(n) < 0.5 / Math.pow(10, d) ? 0 : n;
      return `${col.signed && clean > 0 ? "+" : ""}${clean.toFixed(d)}%`;
    }
    if (col.type === "num" || col.type === "rank") {
      const n = Number(val);
      if (!Number.isFinite(n)) return "—";
      const d = col.decimals ?? (col.type === "rank" ? 0 : 1);
      const clean = Math.abs(n) < 0.5 / Math.pow(10, d) ? 0 : n;
      const prefix = col.signed && clean > 0 ? "+" : "";
      return `${prefix}${clean.toFixed(d)}`;
    }
    return String(val);
  }

  const NBA_TEAM_COLORS = {
    ATL: ["#C8102E", "#FFFFFF"],
    BOS: ["#007A33", "#FFFFFF"],
    BKN: ["#111827", "#FFFFFF"],
    BRK: ["#111827", "#FFFFFF"],
    CHA: ["#00788C", "#FFFFFF"],
    CHO: ["#00788C", "#FFFFFF"],
    CHI: ["#CE1141", "#FFFFFF"],
    CLE: ["#860038", "#FFFFFF"],
    DAL: ["#00538C", "#FFFFFF"],
    DEN: ["#FEC524", "#0E2240"],
    DET: ["#C8102E", "#FFFFFF"],
    GS:  ["#1D428A", "#FFFFFF"],
    GSW: ["#1D428A", "#FFFFFF"],
    HOU: ["#CE1141", "#FFFFFF"],
    IND: ["#FDBB30", "#002D62"],
    LAC: ["#C8102E", "#FFFFFF"],
    LAL: ["#FDB927", "#111827"],
    MEM: ["#5D76A9", "#FFFFFF"],
    MIA: ["#98002E", "#FFFFFF"],
    MIL: ["#00471B", "#FFFFFF"],
    MIN: ["#0C2340", "#FFFFFF"],
    NO:  ["#0C2340", "#FFFFFF"],
    NOP: ["#0C2340", "#FFFFFF"],
    NY:  ["#006BB6", "#FFFFFF"],
    NYK: ["#006BB6", "#FFFFFF"],
    OKC: ["#007AC1", "#FFFFFF"],
    ORL: ["#0077C0", "#FFFFFF"],
    PHI: ["#006BB6", "#FFFFFF"],
    PHO: ["#C2410C", "#FFFFFF"],
    PHX: ["#C2410C", "#FFFFFF"],
    POR: ["#C81E2B", "#FFFFFF"],
    SA:  ["#1F2937", "#FFFFFF"],
    SAS: ["#1F2937", "#FFFFFF"],
    SAC: ["#5A2D81", "#FFFFFF"],
    TOR: ["#CE1141", "#FFFFFF"],
    UTA: ["#002B5C", "#FFFFFF"],
    UTAH:["#002B5C", "#FFFFFF"],
    WAS: ["#002B5C", "#FFFFFF"],
    WSH: ["#002B5C", "#FFFFFF"],
  };

  const NBA_TEAM_ALIAS = {
    GS: "GSW",
    NO: "NOP",
    NY: "NYK",
    SA: "SAS",
    UTAH: "UTA",
    WSH: "WAS",
    PHO: "PHX",
    BRK: "BKN",
    CHO: "CHA",
  };

  function normalizeNbaTeamCode(team) {
    const raw = String(team || "").trim().toUpperCase();
    if (!raw) return "";
    const canon = NBA_TEAM_ALIAS[raw] || raw;
    return NBA_TEAM_COLORS[canon] ? canon : "";
  }

  function getNbaTeamStyle(team) {
    const raw = String(team || "").trim().toUpperCase();
    const canon = NBA_TEAM_ALIAS[raw] || raw;
    const pair = NBA_TEAM_COLORS[canon] || NBA_TEAM_COLORS[raw];
    if (pair) return { code: canon, bg: pair[0], fg: pair[1] };
    return { code: raw.slice(0, 3) || "NBA", bg: "#253445", fg: "#F4F7FA" };
  }

  const ASSET_BASE = global.LOCKIN_STATIC_MODE ? "./static/assets" : "/static/assets";

  function getTeamLogoUrl(team) {
    const canon = normalizeNbaTeamCode(team);
    return canon ? `${ASSET_BASE}/logos/${canon.toLowerCase()}.png` : "";
  }

  function getPlayerPhotoUrl(playerId) {
    const id = String(playerId ?? "").trim();
    if (!/^[A-Za-z0-9_-]{1,24}$/.test(id)) return "";
    return `${ASSET_BASE}/players/${encodeURIComponent(id)}.webp`;
  }

  function getPlayerPortraitUrl(playerId) {
    const id = String(playerId ?? "").trim();
    if (!/^[A-Za-z0-9_-]{1,24}$/.test(id)) return "";
    return `${ASSET_BASE}/players/${encodeURIComponent(id)}.webp`;
  }

  function playerInitials(name) {
    const parts = String(name || "")
      .trim()
      .split(/\s+/)
      .filter((p) => p && !/^(jr\.?|sr\.?|ii|iii|iv|v)$/i.test(p));
    if (!parts.length) return "?";
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
  }

  function renderTeamLogoBadge(team, extraClass = "") {
    if (!team) return "";
    const st = getNbaTeamStyle(team);
    const logoUrl = getTeamLogoUrl(team);
    const cls = extraClass ? `nba-logo-badge ${extraClass}` : "nba-logo-badge";
    if (!logoUrl) {
      return `<span class="${cls} img-fallback" style="background:${st.bg};color:${st.fg}" title="${escapeHtml(st.code)}"><span class="nba-logo-code">${escapeHtml(st.code)}</span></span>`;
    }
    return `<span class="${cls}" style="--team-accent:${st.bg};--team-ink:${st.fg}" title="${escapeHtml(st.code)}"><img class="nba-logo-img" src="${logoUrl}" alt="" width="15" height="15" loading="lazy" decoding="async" referrerpolicy="no-referrer" onerror="this.parentElement.classList.add('img-fallback')" /><span class="nba-logo-code">${escapeHtml(st.code)}</span></span>`;
  }

  function renderNbaBadge(team, extraClass = "") {
    return renderTeamLogoBadge(team, extraClass);
  }

  function renderPlayerAvatar(playerId, playerName, team, opts = {}) {
    const size = [22, 28, 36, 44, 48].includes(Number(opts.size)) ? Number(opts.size) : 28;
    const eager = Boolean(opts.eager);
    const showTeamCorner = Boolean(opts.showTeamCorner);
    const extraClass = opts.extraClass ? ` ${opts.extraClass}` : "";
    const st = getNbaTeamStyle(team);
    const photoUrl = getPlayerPhotoUrl(playerId);
    const initials = playerInitials(playerName);
    const loadAttrs = eager ? "" : ' loading="lazy"';
    const imgHtml = photoUrl
      ? `<img class="pa-img" src="${photoUrl}" alt="${escapeHtml(playerName || "")}" width="${size}" height="${size}"${loadAttrs} decoding="async" referrerpolicy="no-referrer" onload="this.parentElement.classList.add('img-loaded')" onerror="this.parentElement.classList.add('img-fallback')" />`
      : "";
    let cornerHtml = "";
    if (showTeamCorner && team) {
      const logoUrl = getTeamLogoUrl(team);
      const cornerImg = logoUrl
        ? `<img class="pa-team-logo" src="${logoUrl}" alt="${escapeHtml(st.code)}" width="13" height="13"${loadAttrs} decoding="async" referrerpolicy="no-referrer" onerror="this.parentElement.classList.add('img-fallback')" />`
        : "";
      cornerHtml = `<span class="pa-team-corner${logoUrl ? "" : " img-fallback"}" style="--team-accent:${st.bg};--team-ink:${st.fg}" title="${escapeHtml(st.code)}">${cornerImg}<span class="pa-team-txt">${escapeHtml(st.code)}</span></span>`;
    }
    const wrapCls = `player-avatar pa-${size}${photoUrl ? "" : " img-fallback"}${extraClass}`;
    return `<span class="${wrapCls}" style="--team-accent:${st.bg};--team-ink:${st.fg}"><span class="pa-initials" aria-hidden="true">${escapeHtml(initials)}</span>${imgHtml}${cornerHtml}</span>`;
  }

  function renderPlayerPortrait(playerId, playerName, team, opts = {}) {
    const variant = ["starter", "bench", "hero"].includes(opts.variant) ? opts.variant : "starter";
    const eager = Boolean(opts.eager);
    const extraClass = opts.extraClass ? ` ${opts.extraClass}` : "";
    const st = getNbaTeamStyle(team);
    const portraitUrl = getPlayerPortraitUrl(playerId);
    const initials = playerInitials(playerName);
    const imgHtml = portraitUrl
      ? `<img class="ck-portrait-img" src="${portraitUrl}" alt="${escapeHtml(playerName || "")}" loading="${eager ? "eager" : "lazy"}" decoding="async" referrerpolicy="no-referrer" onload="this.parentElement.classList.add('img-loaded')" onerror="this.parentElement.classList.add('img-fallback')" />`
      : "";
    const wrapCls = `ck-portrait ck-portrait-${variant}${portraitUrl ? "" : " img-fallback"}${extraClass}`;
    return `<span class="${wrapCls}" style="--team-accent:${st.bg};--team-ink:${st.fg}"><span class="ck-portrait-fb" aria-hidden="true">${escapeHtml(initials)}</span>${imgHtml}</span>`;
  }

  function badgeClassFor(raw) {
    const t = String(raw || "").trim().toUpperCase();
    if (!t || t === "—" || t === "-") return "badge-slate";
    if (t === "SIM" || t === "SIM UNLOCK" || t.startsWith("SIM ")) return "badge-sim";
    if (
      t.includes("LOCK") && !t.includes("PASS") ||
      t === "SAVED" ||
      t === "MUST START" ||
      t === "ELITE" ||
      t.includes("STEAL") ||
      t === "A+" || t === "A" ||
      t === "HEALTHY" || t === "ACTIVE" || t === "SOLID HIT" || t === "SMASH" ||
      t === "STICKY BREAKOUT"
    ) return "badge-emerald";
    if (
      t === "A-" || t === "B+" || t === "B" ||
      t === "AUTO" || t === "UPCOMING" || t === "NEW ADD" || t === "KEEP" || t === "WATCH" || t.includes("FAIR") ||
      t === "YOUTH UPSIDE" || t === "DURABLE CORE"
    ) return "badge-cyan";
    if (
      t.includes("PASS") && t.includes("LOCK") ||
      t === "OPEN" || t === "SWAP OUT" || t === "HOLD" || t === "WAIT" || t === "DTD" || t === "GTD" ||
      t === "QUESTIONABLE" || t.startsWith("INJ") || t === "B-" || t === "C+" || t === "C" || t === "PLAYED_OPEN" ||
      t === "SHORT-TERM RENTAL" || t === "WATCH RETURN" || t === "IR STASH"
    ) return "badge-amber";
    if (
      t.includes("PASS") || t === "OUT" || t === "IR" || t === "FADE" ||
      t.includes("BUST") || t.includes("MISS") || t === "D" || t === "D-" || t === "F" ||
      t.startsWith("FRAGILE")
    ) return "badge-rose";
    if (t === "BENCH" || t === "DONE" || t === "INELIGIBLE") return "badge-slate";
    return "badge-slate";
  }

  function computeGradientCss(val, stats, mode) {
    if (!mode || val === null || val === undefined || !Number.isFinite(Number(val))) return "";
    const n = Number(val);
    if (mode === "div") {
      const maxAbs = stats.maxAbs || 0;
      if (maxAbs <= 1e-9 || Math.abs(n) <= 1e-9) return "";
      const t = Math.min(1, Math.abs(n) / maxAbs);
      const alpha = 0.10 + 0.28 * Math.pow(t, 0.85);
      return n > 0
        ? `background: rgba(49, 207, 142, ${alpha.toFixed(3)}); color: #F4FBF8;`
        : `background: rgba(251, 113, 133, ${alpha.toFixed(3)}); color: #FFF1F2;`;
    }
    if (mode === "seq" || mode === "rev") {
      const span = (stats.max - stats.min);
      if (!Number.isFinite(span) || span <= 1e-9) return "";
      let t = (n - stats.min) / span;
      if (mode === "rev") t = 1 - t;
      t = Math.max(0, Math.min(1, t));
      if (t < 0.08) return "";
      if (t < 0.5) {
        const u = t / 0.5;
        const alpha = 0.08 + 0.14 * u;
        return `background: rgba(56, 189, 248, ${alpha.toFixed(3)}); color: #F4F7FA;`;
      }
      const u = (t - 0.5) / 0.5;
      const alpha = 0.20 + 0.18 * u;
      const r = Math.round(56 * (1 - u) + 49 * u);
      const g = Math.round(189 * (1 - u) + 207 * u);
      const b = Math.round(248 * (1 - u) + 142 * u);
      return `background: rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)}); color: #F8FAFC;`;
    }
    return "";
  }

  function computeSmartWidths(cols, rows, availPx) {
    const headerFont = "700 12px 'DM Sans', system-ui, sans-serif";
    const numFont = "500 12.5px 'JetBrains Mono', monospace";
    const subFont = "500 11.5px 'JetBrains Mono', monospace";
    const textFont = "500 13px 'DM Sans', system-ui, sans-serif";
    const badgeFont = "700 11.5px 'DM Sans', system-ui, sans-serif";
    const sampleRows = rows.slice(0, 45);

    const specs = cols.map((col) => {
      if (col.type === "checkbox") {
        return {
          min: col.minWidth || 44,
          ideal: col.idealWidth || 48,
          max: col.maxWidth || 58,
          flex: col.flex ?? 0,
        };
      }
      if (col.type === "lock_controls") {
        return {
          min: col.minWidth || 146,
          ideal: col.idealWidth || 154,
          max: col.maxWidth || 176,
          flex: col.flex ?? 0.12,
        };
      }
      if (col.type === "select") {
        return {
          min: col.minWidth || 92,
          ideal: col.idealWidth || 106,
          max: col.maxWidth || 128,
          flex: col.flex ?? 0,
        };
      }
      const hdrW = measureTextPx(String(col.label || "").toUpperCase(), headerFont) + 22;
      const cFont = (col.type === "num" || col.type === "pct" || col.type === "rank" || col.type === "code")
        ? numFont
        : (col.type === "badge" ? badgeFont : textFont);
      let maxValW = 0;
      let maxSubW = 0;
      for (const r of sampleRows) {
        let disp = formatCellValue(r[col.key], col, r);
        if (col.type === "badge") disp = disp.toUpperCase();
        if (col.teamKey && r[col.teamKey]) disp += ` ${r[col.teamKey]} `;
        const w = measureTextPx(disp, cFont);
        if (w > maxValW) maxValW = w;
        if ((col.type === "num" || col.type === "pct") && (col.subKey || typeof col.subFormat === "function")) {
          const sv = typeof col.subFormat === "function" ? col.subFormat(r[col.subKey], r) : r[col.subKey];
          if (sv !== null && sv !== undefined && sv !== "" && sv !== "—") {
            const sw = measureTextPx(String(sv), subFont);
            if (sw > maxSubW) maxSubW = sw;
          }
        }
      }

      if (col.type === "rank") {
        const w = Math.max(col.minWidth || 50, Math.ceil(Math.max(hdrW, maxValW + 18)));
        return {
          min: col.minWidth || w,
          ideal: col.idealWidth || w,
          max: col.maxWidth || Math.max(w, 72),
          flex: col.flex ?? 0,
        };
      }
      if (col.type === "code") {
        const w = Math.max(col.minWidth || 52, Math.ceil(Math.max(hdrW, maxValW + 20)));
        return {
          min: col.minWidth || w,
          ideal: col.idealWidth || Math.min(w + 4, 110),
          max: col.maxWidth || 128,
          flex: col.flex ?? 0.08,
        };
      }
      if (col.type === "num" || col.type === "pct") {
        const cappedSubW = Math.min(maxSubW, 74);
        const w = Math.max(col.minWidth || 54, Math.ceil(Math.max(hdrW, maxValW + 20, cappedSubW + 18)));
        return {
          min: col.minWidth || Math.min(w, 68),
          ideal: col.idealWidth || Math.min(w + 4, 132),
          max: col.maxWidth || 165,
          flex: col.flex ?? 0.12,
        };
      }
      if (col.type === "bar") {
        const w = Math.max(col.minWidth || 96, Math.ceil(Math.max(hdrW, maxValW + 64)));
        return {
          min: col.minWidth || 92,
          ideal: col.idealWidth || Math.min(w, 136),
          max: col.maxWidth || 170,
          flex: col.flex ?? 0.20,
        };
      }
      if (col.type === "badge") {
        const w = Math.max(col.minWidth || 72, Math.ceil(Math.max(hdrW, maxValW + 26)));
        return {
          min: col.minWidth || Math.min(w, 96),
          ideal: col.idealWidth || Math.min(w, 165),
          max: col.maxWidth || 195,
          flex: col.flex ?? 0.12,
        };
      }
      if (col.type === "player" || col.pinned) {
        const hasAvatars = sampleRows.some((r) => r && r.player_id);
        if (availPx > 0 && availPx < 560) {
          return hasAvatars
            ? { min: 158, ideal: 172, max: 190, flex: 0.4 }
            : { min: 110, ideal: 122, max: 138, flex: 0.3 };
        }
        const pad = hasAvatars ? 112 : 26;
        const measured = Math.ceil(Math.max(hdrW, maxValW + pad));
        const min = col.minWidth || (hasAvatars ? 218 : 148);
        const max = col.maxWidth || (hasAvatars ? 340 : 300);
        const ideal = col.idealWidth
          ? Math.max(min, Math.min(col.idealWidth, Math.max(min, measured)))
          : Math.max(min, Math.min(hasAvatars ? 280 : 230, measured));
        return { min, ideal, max, flex: col.flex ?? 1.05 };
      }
      if (col.type === "schedule") {
        return {
          min: col.minWidth || 195,
          ideal: col.idealWidth || 215,
          max: col.maxWidth || 380,
          flex: col.flex ?? 1.8,
        };
      }
      // Flexible context/note column
      const w = Math.max(col.minWidth || 92, Math.min(260, Math.ceil(Math.max(hdrW, maxValW + 22))));
      return {
        min: col.minWidth || 84,
        ideal: col.idealWidth || w,
        max: col.maxWidth || 480,
        flex: col.flex ?? 1.35,
      };
    });

    const sumIdeal = specs.reduce((acc, s) => acc + s.ideal, 0);
    const widths = specs.map((s) => s.ideal);

    if (availPx > 200 && sumIdeal < availPx - 8) {
      let remaining = availPx - sumIdeal - 4;
      // Distribute extra space iteratively respecting max bounds so table fills wide containers cleanly
      for (let pass = 0; pass < 3 && remaining > 4; pass++) {
        const flexSum = specs.reduce((acc, s, i) => (widths[i] < s.max ? acc + s.flex : acc), 0);
        if (flexSum <= 0) break;
        let used = 0;
        specs.forEach((s, i) => {
          if (s.flex > 0 && widths[i] < s.max) {
            const add = Math.min(s.max - widths[i], remaining * (s.flex / flexSum));
            widths[i] = Math.round(widths[i] + add);
            used += add;
          }
        });
        if (used <= 0.5) break;
        remaining -= used;
      }
    } else if (availPx >= 760 && sumIdeal > availPx) {
      const sumMin = specs.reduce((acc, s) => acc + s.min, 0);
      if (sumMin <= availPx - 2) {
        const excess = sumIdeal - (availPx - 2);
        const totalSlack = specs.reduce((acc, s) => acc + Math.max(0, s.ideal - s.min), 0);
        if (totalSlack > 0) {
          let trimmed = 0;
          specs.forEach((s, i) => {
            const slack = Math.max(0, s.ideal - s.min);
            if (slack > 0) {
              const cut = Math.min(slack, Math.floor((excess * slack) / totalSlack));
              widths[i] = s.ideal - cut;
              trimmed += cut;
            }
          });
          // Trim remaining rounding pixels one by one from columns still above min
          let rem = (sumIdeal - trimmed) - (availPx - 2);
          for (let i = specs.length - 1; i >= 0 && rem > 0; i--) {
            const canCut = widths[i] - specs[i].min;
            if (canCut > 0) {
              const take = Math.min(canCut, rem);
              widths[i] -= take;
              rem -= take;
            }
          }
        }
      }
    }
    return widths;
  }

  // Tooltip controller bound cleanly once (supports hover + touch tap-to-toggle)
  let _ttEl = null;
  let _ttPinnedTarget = null;
  let _ttGlobalBound = false;
  function getTooltipEl() {
    if (!_ttEl) _ttEl = document.getElementById("floating-tooltip");
    return _ttEl;
  }
  function _ensureTooltipGlobalListeners() {
    if (_ttGlobalBound) return;
    _ttGlobalBound = true;
    document.addEventListener("click", (e) => {
      if (!_ttPinnedTarget) return;
      if (_ttPinnedTarget.contains(e.target)) return;
      hideTooltip();
    });
    window.addEventListener("scroll", () => {
      hideTooltip();
    }, true);
    window.addEventListener("blur", () => {
      hideTooltip();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") hideTooltip();
    });
  }
  function showTooltip(target, text) {
    const el = getTooltipEl();
    if (!el || !text) return;
    el.textContent = text;
    el.classList.add("visible");
    el.setAttribute("aria-hidden", "false");
    const rect = target.getBoundingClientRect();
    const ttW = Math.min(290, el.offsetWidth || 220);
    let left = rect.left + rect.width / 2 - ttW / 2;
    left = Math.max(10, Math.min(window.innerWidth - ttW - 10, left));
    let top = rect.bottom + 8;
    if (top + 80 > window.innerHeight) {
      top = Math.max(10, rect.top - (el.offsetHeight || 48) - 8);
    }
    el.style.left = `${Math.round(left)}px`;
    el.style.top = `${Math.round(top)}px`;
  }
  function hideTooltip() {
    _ttPinnedTarget = null;
    const el = getTooltipEl();
    if (!el) return;
    el.classList.remove("visible");
    el.setAttribute("aria-hidden", "true");
  }
  function bindTooltip(el, text) {
    if (!el || !text) return;
    _ensureTooltipGlobalListeners();
    el.addEventListener("mouseenter", () => showTooltip(el, text));
    el.addEventListener("mouseleave", () => {
      if (_ttPinnedTarget !== el) hideTooltip();
    });
    el.addEventListener("click", (e) => {
      if (e.target && e.target.closest("input, select, button, a")) return;
      e.stopPropagation();
      if (_ttPinnedTarget === el) {
        _ttPinnedTarget = null;
        hideTooltip();
      } else {
        _ttPinnedTarget = el;
        showTooltip(el, text);
      }
    });
  }

  function renderSmartTable(opts) {
    const container = typeof opts.container === "string"
      ? document.querySelector(opts.container)
      : opts.container;
    if (!container) return null;

    const rawRows = Array.isArray(opts.rows) ? opts.rows : [];
    const defaultPageSize = opts.pageSize !== undefined
      ? Math.max(0, Number(opts.pageSize) || 0)
      : (rawRows.length > 30 ? 25 : 0);

    const state = {
      rows: rawRows,
      allCols: opts.columns || [],
      showAllCols: Boolean(opts.initialShowAll),
      search: "",
      presetIdx: opts.defaultPresetIdx ?? 0,
      sortKey: opts.defaultSort ? opts.defaultSort.key : null,
      sortAsc: opts.defaultSort ? Boolean(opts.defaultSort.asc) : true,
      filters: {},
      quickFilterId: (Array.isArray(opts.quickFilters) && opts.quickFilters[0]) ? opts.quickFilters[0].id : null,
      manualWidths: {},
      viewMode: opts.defaultViewMode || "auto",
      visibleCount: defaultPageSize > 0 ? defaultPageSize : Infinity,
    };

    if (opts.presets && opts.presets[state.presetIdx]) {
      state.sortKey = opts.presets[state.presetIdx].key;
      state.sortAsc = opts.presets[state.presetIdx].asc;
    }

    container.innerHTML = "";
    const shell = document.createElement("div");
    shell.className = "smart-table-shell";

    // Toolbar
    const toolbar = document.createElement("div");
    toolbar.className = "smart-table-toolbar";
    const tbLeft = document.createElement("div");
    tbLeft.className = "st-toolbar-left";
    const tbRight = document.createElement("div");
    tbRight.className = "st-toolbar-right";

    let searchInput = null;
    if (opts.searchable !== false) {
      searchInput = document.createElement("input");
      searchInput.type = "search";
      searchInput.className = "st-search";
      searchInput.placeholder = opts.searchPlaceholder || "Filter player, team, context...";
      searchInput.addEventListener("input", () => {
        state.search = searchInput.value.trim().toLowerCase();
        state.visibleCount = defaultPageSize > 0 ? defaultPageSize : Infinity;
        drawTable();
      });
      tbLeft.appendChild(searchInput);
    }

    if (Array.isArray(opts.filters)) {
      opts.filters.forEach((f) => {
        const sel = document.createElement("select");
        sel.className = "st-filter-select";
        const optAll = document.createElement("option");
        optAll.value = "";
        optAll.textContent = `${f.label}: All`;
        sel.appendChild(optAll);
        (f.options || []).forEach((v) => {
          const o = document.createElement("option");
          o.value = v;
          o.textContent = v;
          sel.appendChild(o);
        });
        sel.addEventListener("change", () => {
          state.filters[f.key] = sel.value;
          state.visibleCount = defaultPageSize > 0 ? defaultPageSize : Infinity;
          drawTable();
        });
        tbLeft.appendChild(sel);
      });
    }

    if (Array.isArray(opts.presets) && opts.presets.length > 0) {
      const pSel = document.createElement("select");
      pSel.className = "st-preset-select";
      opts.presets.forEach((p, idx) => {
        const o = document.createElement("option");
        o.value = String(idx);
        o.textContent = `Sort: ${p.label}`;
        if (idx === state.presetIdx) o.selected = true;
        pSel.appendChild(o);
      });
      pSel.addEventListener("change", () => {
        const p = opts.presets[Number(pSel.value)];
        if (p) {
          state.sortKey = p.key;
          state.sortAsc = p.asc;
          state.visibleCount = defaultPageSize > 0 ? defaultPageSize : Infinity;
          drawTable();
        }
      });
      tbRight.appendChild(pSel);
    }

    const hasOptional = state.allCols.some((c) => c.optional);
    if (hasOptional) {
      const lbl = document.createElement("label");
      lbl.className = "pill-check";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = state.showAllCols;
      cb.addEventListener("change", () => {
        state.showAllCols = cb.checked;
        drawTable();
      });
      lbl.appendChild(cb);
      lbl.appendChild(document.createTextNode(opts.allColsLabel || `All Columns (${state.allCols.length})`));
      tbRight.appendChild(lbl);
    }

    let btnCards = null;
    let btnTable = null;
    if (opts.responsiveCards !== false) {
      const vt = document.createElement("div");
      vt.className = "st-view-toggle";
      vt.setAttribute("role", "group");
      vt.setAttribute("aria-label", "Display layout");

      btnCards = document.createElement("button");
      btnCards.type = "button";
      btnCards.className = "st-view-btn";
      btnCards.textContent = "Cards";
      btnCards.addEventListener("click", () => {
        state.viewMode = "cards";
        drawTable();
      });

      btnTable = document.createElement("button");
      btnTable.type = "button";
      btnTable.className = "st-view-btn";
      btnTable.textContent = "Table";
      btnTable.addEventListener("click", () => {
        state.viewMode = "table";
        drawTable();
      });

      vt.appendChild(btnCards);
      vt.appendChild(btnTable);
      tbRight.appendChild(vt);
    }

    const rowCountSpan = document.createElement("span");
    rowCountSpan.className = "st-row-count";
    tbRight.appendChild(rowCountSpan);

    let nControlGroups = 0;
    if (searchInput) nControlGroups += 1;
    if (Array.isArray(opts.filters) && opts.filters.length > 0) nControlGroups += 1;
    if (Array.isArray(opts.presets) && opts.presets.length > 0) nControlGroups += 1;
    if (hasOptional) nControlGroups += 1;
    if (opts.responsiveCards !== false) nControlGroups += 1;

    if (opts.mobileCollapseControls !== false && nControlGroups >= 2) {
      const mobHead = document.createElement("div");
      mobHead.className = "st-mobile-tb-head";

      const mobToggle = document.createElement("button");
      mobToggle.type = "button";
      mobToggle.className = "st-mobile-filter-toggle";
      mobToggle.setAttribute("aria-expanded", "false");
      mobToggle.textContent = "Filters & Sort ▾";

      const mobCount = document.createElement("span");
      mobCount.className = "st-row-count st-mobile-row-count";
      const syncMobCount = () => { mobCount.textContent = rowCountSpan.textContent; };
      const countObs = typeof MutationObserver === "function" ? new MutationObserver(syncMobCount) : null;
      if (countObs) countObs.observe(rowCountSpan, { childList: true, characterData: true, subtree: true });

      const collapsible = document.createElement("div");
      collapsible.className = "st-toolbar-collapsible is-mobile-collapsed";
      collapsible.appendChild(tbLeft);
      collapsible.appendChild(tbRight);

      mobToggle.addEventListener("click", () => {
        const collapsed = collapsible.classList.toggle("is-mobile-collapsed");
        mobToggle.setAttribute("aria-expanded", collapsed ? "false" : "true");
        mobToggle.textContent = collapsed ? "Filters & Sort ▾" : "Filters & Sort ▴";
      });

      mobHead.appendChild(mobToggle);
      mobHead.appendChild(mobCount);
      toolbar.appendChild(mobHead);
      toolbar.appendChild(collapsible);
    } else {
      toolbar.appendChild(tbLeft);
      toolbar.appendChild(tbRight);
    }

    let quickFilterBar = null;
    if (Array.isArray(opts.quickFilters) && opts.quickFilters.length > 0) {
      quickFilterBar = document.createElement("div");
      quickFilterBar.className = "st-quick-filters";
      quickFilterBar.setAttribute("role", "group");
      quickFilterBar.setAttribute("aria-label", "Quick row filters");
    }

    const scrollBox = document.createElement("div");
    scrollBox.className = "smart-table-scroll";
    scrollBox.tabIndex = 0;
    scrollBox.setAttribute("role", "region");
    scrollBox.setAttribute("aria-label", opts.ariaLabel || opts.searchPlaceholder || "Interactive data table");

    shell.appendChild(toolbar);
    if (quickFilterBar) shell.appendChild(quickFilterBar);
    shell.appendChild(scrollBox);

    if (Array.isArray(opts.legend) && opts.legend.length > 0) {
      const det = document.createElement("details");
      det.className = "legend-details";
      const sum = document.createElement("summary");
      sum.textContent = opts.legendTitle || "ℹ️ Column Legend & Color Key";
      det.appendChild(sum);
      const body = document.createElement("div");
      body.className = "legend-body";
      if (opts.colorKey) {
        const ck = document.createElement("div");
        ck.className = "legend-color-key";
        ck.innerHTML = `<strong>Color Key:</strong> ${escapeHtml(opts.colorKey)}`;
        body.appendChild(ck);
      }
      const grid = document.createElement("div");
      grid.className = "legend-grid";
      opts.legend.forEach(([k, v]) => {
        const item = document.createElement("div");
        item.className = "legend-item";
        item.innerHTML = `<b>${escapeHtml(k)}</b> — ${escapeHtml(v)}`;
        grid.appendChild(item);
      });
      body.appendChild(grid);
      det.appendChild(body);
      shell.appendChild(det);
    }

    container.appendChild(shell);

    function _buildCheckbox(row, col, wrap = true) {
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.className = "st-checkbox";
      cb.checked = Boolean(row[col.key]);
      const isLockedOut = Boolean(col.disabledAll) || Boolean(col.disabledKey && row[col.disabledKey]);
      if (isLockedOut) {
        cb.disabled = true;
        cb.title = col.disabledTooltip || "Auto-locked by Sleeper (week finished or earlier game locked)";
      }
      cb.addEventListener("change", () => {
        if (typeof opts.onCheckboxChange === "function") {
          opts.onCheckboxChange(row, cb.checked, cb);
        }
      });
      if (!wrap) return cb;
      const lbl = document.createElement("label");
      lbl.className = "st-check-wrap";
      lbl.title = cb.title || col.help || col.label || "Toggle lock";
      lbl.appendChild(cb);
      return lbl;
    }

    function _buildSelect(row, col) {
      const raw = row[col.key];
      const sel = document.createElement("select");
      sel.className = "st-cell-select";
      sel.dataset.colKey = col.key;
      const autoLbl = col.autoTextKey
        ? String(row[col.autoTextKey] || "—")
        : (col.autoLabelKey && row[col.autoLabelKey]
          ? `Auto (${row[col.autoLabelKey]})`
          : "Auto");
      const optAuto = document.createElement("option");
      optAuto.value = "";
      optAuto.textContent = autoLbl;
      sel.appendChild(optAuto);

      const optsList = Array.isArray(col.optionsKey ? row[col.optionsKey] : null)
        ? row[col.optionsKey]
        : [];
      optsList.forEach((v) => {
        const o = document.createElement("option");
        if (v && typeof v === "object") {
          o.value = String(v.value ?? "");
          o.textContent = String(v.label ?? v.value ?? "");
        } else {
          o.value = String(v);
          o.textContent = String(v);
        }
        sel.appendChild(o);
      });

      const curVal = raw ? String(raw) : "";
      sel.value = curVal;
      if (curVal) sel.classList.add("pinned-slot");
      if (optsList.length === 0) sel.dataset.noOptions = "1";
      if (Boolean(col.disabledAll) || (col.disabledKey && row[col.disabledKey]) || optsList.length === 0) {
        sel.disabled = true;
      }
      sel.title = col.disabledTooltip
        || (typeof col.titleFn === "function"
          ? col.titleFn(row, curVal)
          : (curVal
            ? `Locked in ${curVal} slot (change or set Auto)`
            : `Optimal slot: ${row[col.autoLabelKey] || "—"} (pick a slot to lock & pin)`));
      sel.addEventListener("change", () => {
        if (typeof opts.onSelectChange === "function") {
          opts.onSelectChange(row, sel.value, sel, col);
        }
      });
      return sel;
    }

    function _buildLockControls(row, col) {
      const wrap = document.createElement("div");
      wrap.className = "st-lock-ctrls-stack";
      let slotSel = null;
      if (col.slotCol) {
        slotSel = _buildSelect(row, col.slotCol);
      }
      let gameSel = null;
      if (col.gameCol) {
        const gOpts = Array.isArray(col.gameCol.optionsKey ? row[col.gameCol.optionsKey] : null)
          ? row[col.gameCol.optionsKey]
          : [];
        if (gOpts.length > 0 || Boolean(row[col.gameCol.key])) {
          gameSel = _buildSelect(row, col.gameCol);
        }
      }
      const noSlot = !slotSel || (slotSel.disabled && slotSel.dataset.noOptions === "1");
      if (noSlot && !gameSel && !row.locked) {
        const na = document.createElement("span");
        na.className = "st-ctrl-na";
        na.textContent = row.lock_source === "OUT" ? "Out" : "Bench / N/A";
        wrap.appendChild(na);
        return wrap;
      }
      if (slotSel) wrap.appendChild(slotSel);
      if (gameSel) wrap.appendChild(gameSel);
      return wrap;
    }

    function _buildBadge(row, col) {
      const raw = row[col.key];
      const txt = raw === null || raw === undefined || raw === "" ? "—" : String(raw);
      const sp = document.createElement("span");
      const tipTxt = col.tooltipKey && row[col.tooltipKey] ? String(row[col.tooltipKey]) : "";
      sp.className = `badge ${badgeClassFor(txt)}${tipTxt ? " has-tip" : ""}`;
      sp.textContent = txt;
      if (tipTxt) {
        bindTooltip(sp, tipTxt);
      } else if (txt.length > 10) {
        sp.title = txt;
      }
      return sp;
    }

    function _buildSchedule(row, col, tipHost) {
      const raw = row[col.key];
      const games = Array.isArray(col.detailKey ? row[col.detailKey] : null) ? row[col.detailKey] : [];
      const wrap = document.createElement("div");
      wrap.className = "sched-pills-wrap";
      if (games.length === 0) {
        const sp = document.createElement("span");
        sp.className = "sched-pill muted";
        sp.textContent = raw ? String(raw) : "Week Complete";
        wrap.appendChild(sp);
      } else {
        const curScore = row.current_score != null ? Number(row.current_score) : null;
        games.forEach((g) => {
          const chip = document.createElement("span");
          const hasUpside = curScore !== null && Number(g.mu) > curScore + 0.5;
          const beatsCut = curScore !== null && g.ev_cutoff != null && curScore >= Number(g.ev_cutoff);
          chip.className = `sched-pill${hasUpside ? " upside" : (beatsCut ? " locked-tier" : "")}`;
          const cutHtml = g.ev_cutoff != null ? `<span class="sched-g-cut">· Cut ${Number(g.ev_cutoff).toFixed(1)}</span>` : "";
          chip.innerHTML = `<span class="sched-g-lbl">${escapeHtml(g.label)}</span><span class="sched-g-ev">${Number(g.mu).toFixed(1)}</span><span class="sched-g-rng">(${Number(g.q16).toFixed(0)}–${Number(g.q84).toFixed(0)})</span>${cutHtml}`;
          wrap.appendChild(chip);
        });
      }
      const tipTxt = col.tooltipKey && row[col.tooltipKey] ? String(row[col.tooltipKey]) : "";
      if (tipTxt) {
        wrap.classList.add("has-tip");
        const host = tipHost || wrap;
        bindTooltip(host, tipTxt);
      }
      return wrap;
    }

    function _buildPlayerHtml(row, col, includeSub = true) {
      const raw = row[col.key];
      const nameTxt = String(raw ?? "—");
      const teamTxt = col.teamKey && row[col.teamKey] ? String(row[col.teamKey]) : "";
      const injRaw = col.injuryKey && row[col.injuryKey] ? String(row[col.injuryKey]).trim() : "";
      const showInj = injRaw && injRaw.toLowerCase() !== "healthy";
      const injCls = /out|ir|sus/i.test(injRaw) ? "inj-pill out" : "inj-pill";
      const injHtml = showInj ? `<span class="${injCls}">${escapeHtml(injRaw)}</span>` : "";
      const avatarHtml = row.player_id ? renderPlayerAvatar(row.player_id, nameTxt, teamTxt, { size: 28 }) : "";
      const teamBadgeHtml = teamTxt ? renderTeamLogoBadge(teamTxt) : "";
      const mainHtml = `${avatarHtml}<span class="st-player-name">${escapeHtml(nameTxt)}</span>${teamBadgeHtml}${injHtml}`;
      if (!includeSub || (!col.slotTagKey && !col.subBadgeKey)) {
        return mainHtml;
      }
      const slotTxt = col.slotTagKey && row[col.slotTagKey] ? String(row[col.slotTagKey]) : "";
      const subBadgeTxt = col.subBadgeKey && row[col.subBadgeKey] ? String(row[col.subBadgeKey]) : "";
      const subParts = [];
      if (slotTxt) subParts.push(`<span class="st-slot-pill">${escapeHtml(slotTxt)}</span>`);
      if (subBadgeTxt) subParts.push(`<span class="badge st-badge-xs ${badgeClassFor(subBadgeTxt)}">${escapeHtml(subBadgeTxt)}</span>`);
      return `<div class="st-player-main">${mainHtml}</div>${subParts.length ? `<div class="st-player-sub">${subParts.join("")}</div>` : ""}`;
    }

    function _buildActionBtn(row, col) {
      const btn = document.createElement("button");
      btn.type = "button";
      const lbl = typeof col.actionLabel === "function" ? col.actionLabel(row) : (col.actionLabel || col.label || "Action");
      const disabled = typeof col.actionDisabledFn === "function" ? Boolean(col.actionDisabledFn(row)) : Boolean(col.disabledAll);
      if (lbl === "" || lbl == null) {
        const blank = document.createElement("span");
        blank.className = "muted";
        blank.textContent = "—";
        return blank;
      }
      const cls = typeof col.actionClass === "function" ? (col.actionClass(row) || "") : (col.actionClass || "btn-ghost");
      btn.className = `btn btn-xs st-action-btn ${cls}`.trim();
      btn.textContent = String(lbl);
      btn.disabled = disabled;
      if (typeof col.onAction === "function") {
        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          col.onAction(row, btn);
        });
      }
      return btn;
    }

    function _resolveViewMode() {
      if (opts.responsiveCards === false) return "table";
      if (state.viewMode === "cards" || state.viewMode === "table") return state.viewMode;
      const w = shell.clientWidth || 0;
      return (window.innerWidth <= 860 || (w > 0 && w <= 560)) ? "cards" : "table";
    }

    let _lastEffMode = _resolveViewMode();
    let _lastAvailW = scrollBox.clientWidth || shell.clientWidth || 0;

    function _renderQuickFilters() {
      if (!quickFilterBar || !Array.isArray(opts.quickFilters)) return;
      quickFilterBar.innerHTML = "";
      opts.quickFilters.forEach((qf, idx) => {
        const cnt = typeof qf.fn === "function" ? state.rows.filter(qf.fn).length : state.rows.length;
        if (idx > 0 && cnt === 0) return;
        const btn = document.createElement("button");
        btn.type = "button";
        const isActive = state.quickFilterId === qf.id;
        btn.className = `st-qf-btn${isActive ? " active" : ""}`;
        btn.setAttribute("aria-pressed", isActive ? "true" : "false");
        btn.innerHTML = `<span>${escapeHtml(qf.label)}</span><span class="st-qf-cnt">${cnt}</span>`;
        btn.addEventListener("click", () => {
          state.quickFilterId = qf.id;
          state.visibleCount = defaultPageSize > 0 ? defaultPageSize : Infinity;
          drawTable();
        });
        quickFilterBar.appendChild(btn);
      });
    }

    function _buildPagerBar(shownCount, totalCount) {
      const rem = totalCount - shownCount;
      if (rem <= 0) return null;
      const bar = document.createElement("div");
      bar.className = "st-pager-bar";
      const info = document.createElement("span");
      info.className = "st-pager-info muted";
      info.textContent = `Showing ${shownCount} of ${totalCount}`;
      bar.appendChild(info);

      const nextStep = Math.min(defaultPageSize > 0 ? defaultPageSize : 25, rem);
      const moreBtn = document.createElement("button");
      moreBtn.type = "button";
      moreBtn.className = "btn btn-xs btn-ghost st-pager-more";
      moreBtn.textContent = `Show ${nextStep} More`;
      moreBtn.addEventListener("click", () => {
        state.visibleCount = shownCount + nextStep;
        drawTable();
      });
      bar.appendChild(moreBtn);

      if (rem > nextStep) {
        const allBtn = document.createElement("button");
        allBtn.type = "button";
        allBtn.className = "btn btn-xs btn-ghost st-pager-all";
        allBtn.textContent = `Show All (${totalCount})`;
        allBtn.addEventListener("click", () => {
          state.visibleCount = Infinity;
          drawTable();
        });
        bar.appendChild(allBtn);
      }
      return bar;
    }

    function drawTable() {
      const activeCols = state.allCols.filter((c) => !c.optional || state.showAllCols);

      if (quickFilterBar) _renderQuickFilters();
      const activeQf = (Array.isArray(opts.quickFilters) && state.quickFilterId)
        ? opts.quickFilters.find((qf) => qf.id === state.quickFilterId)
        : null;

      // Filter rows
      let filtered = state.rows.filter((r) => {
        if (activeQf && typeof activeQf.fn === "function" && !activeQf.fn(r)) return false;
        for (const [fk, fv] of Object.entries(state.filters)) {
          if (fv && String(r[fk] ?? "") !== fv) return false;
        }
        if (state.search) {
          const hay = activeCols
            .filter((c) => c.type !== "action")
            .map((c) => `${r[c.key] ?? ""} ${c.teamKey ? (r[c.teamKey] ?? "") : ""} ${c.subBadgeKey ? (r[c.subBadgeKey] ?? "") : ""} ${c.slotTagKey ? (r[c.slotTagKey] ?? "") : ""}`)
            .join(" ")
            .toLowerCase();
          if (!hay.includes(state.search)) return false;
        }
        return true;
      });

      // Sort
      if (state.sortKey) {
        const sCol = state.allCols.find((c) => c.key === state.sortKey);
        filtered = [...filtered].sort((ra, rb) => compareVals(ra[state.sortKey], rb[state.sortKey], state.sortAsc, sCol));
      }

      const visibleRows = (defaultPageSize > 0 && filtered.length > state.visibleCount)
        ? filtered.slice(0, state.visibleCount)
        : filtered;

      rowCountSpan.textContent = (defaultPageSize > 0 && filtered.length > visibleRows.length)
        ? `Showing ${visibleRows.length}/${filtered.length}`
        : `${filtered.length}/${state.rows.length} rows`;

      // Column statistics for gradients / bars (always computed across ALL filtered rows)
      const statsMap = {};
      activeCols.forEach((col) => {
        if (!col.grad && col.type !== "bar") return;
        let min = Infinity, max = -Infinity, maxAbs = 0;
        filtered.forEach((r) => {
          const v = Number(r[col.key]);
          if (Number.isFinite(v)) {
            if (v < min) min = v;
            if (v > max) max = v;
            if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
          }
        });
        statsMap[col.key] = { min, max, maxAbs };
      });

      const effMode = _resolveViewMode();
      _lastEffMode = effMode;
      if (btnCards && btnTable) {
        btnCards.classList.toggle("active", effMode === "cards");
        btnCards.setAttribute("aria-pressed", effMode === "cards" ? "true" : "false");
        btnTable.classList.toggle("active", effMode === "table");
        btnTable.setAttribute("aria-pressed", effMode === "table" ? "true" : "false");
      }
      scrollBox.classList.toggle("cards-mode", effMode === "cards");

      if (effMode === "cards") {
        const wrap = document.createElement("div");
        wrap.className = "st-cards-wrap";
        if (filtered.length === 0) {
          const empty = document.createElement("div");
          empty.className = "muted";
          empty.style.padding = "18px";
          empty.style.textAlign = "center";
          empty.textContent = "No matching rows.";
          wrap.appendChild(empty);
        } else if (typeof opts.cardRenderer === "function") {
          const colByKey = {};
          state.allCols.forEach((c) => {
            colByKey[c.key] = c;
            if (c.slotCol && c.slotCol.key) colByKey[c.slotCol.key] = c.slotCol;
            if (c.gameCol && c.gameCol.key) colByKey[c.gameCol.key] = c.gameCol;
            if (c.subBadgeKey && !colByKey[c.subBadgeKey]) {
              colByKey[c.subBadgeKey] = { key: c.subBadgeKey, type: "badge" };
            }
          });
          const helpers = {
            escapeHtml,
            badgeClassFor,
            formatCellValue,
            buildCheckbox: (r, k, wrapLbl = false) => _buildCheckbox(r, colByKey[k], wrapLbl),
            buildSelect: (r, k) => _buildSelect(r, colByKey[k]),
            buildBadge: (r, k) => _buildBadge(r, colByKey[k] || { key: k, type: "badge" }),
            buildSchedule: (r, k) => _buildSchedule(r, colByKey[k]),
            buildPlayerHtml: (r, k, includeSub = false) => _buildPlayerHtml(r, colByKey[k], includeSub),
          };
          visibleRows.forEach((row) => {
            const card = opts.cardRenderer(row, helpers);
            if (card) {
              const extraCls = typeof opts.rowClassFn === "function" ? (opts.rowClassFn(row) || "") : "";
              if (extraCls) {
                extraCls.split(/\s+/).filter(Boolean).forEach((cls) => card.classList.add(cls));
              }
              wrap.appendChild(card);
            }
          });
        } else {
          const headCol = activeCols.find((c) => c.type === "player" || c.pinned) || activeCols[0];
          visibleRows.forEach((row) => {
            const extraCls = typeof opts.rowClassFn === "function" ? (opts.rowClassFn(row) || "") : "";
            const card = document.createElement("div");
            card.className = `st-mobile-card${extraCls ? ` ${extraCls}` : ""}${row.sim_modified ? " st-tr-sim" : ""}${row._dirty ? (row._dirtySim ? " st-row-sim-dirty" : " st-row-dirty") : ""}`;
            if (row.player_id != null) card.dataset.pid = String(row.player_id);

            if (headCol) {
              const hd = document.createElement("div");
              hd.className = "st-mc-head";
              if (headCol.type === "player") {
                hd.innerHTML = _buildPlayerHtml(row, headCol, true);
              } else if (headCol.type === "badge") {
                hd.appendChild(_buildBadge(row, headCol));
              } else {
                hd.textContent = formatCellValue(row[headCol.key], headCol, row);
              }
              card.appendChild(hd);
            }

            const grid = document.createElement("div");
            grid.className = "st-mc-grid";
            activeCols.forEach((col) => {
              if (col === headCol) return;
              const item = document.createElement("div");
              item.className = `st-mc-item${col.type === "schedule" || col.type === "lock_controls" ? " full" : ""}`;
              const lbl = document.createElement("div");
              lbl.className = "st-mc-lbl";
              lbl.textContent = col.label;
              item.appendChild(lbl);

              const val = document.createElement("div");
              const isNum = col.type === "num" || col.type === "pct" || col.type === "bar" || col.type === "rank";
              val.className = `st-mc-val${isNum ? " num" : ""}`;

              if (col.type === "checkbox") {
                val.appendChild(_buildCheckbox(row, col, true));
              } else if (col.type === "select") {
                val.appendChild(_buildSelect(row, col));
              } else if (col.type === "lock_controls") {
                val.appendChild(_buildLockControls(row, col));
              } else if (col.type === "badge") {
                val.appendChild(_buildBadge(row, col));
              } else if (col.type === "schedule") {
                val.appendChild(_buildSchedule(row, col));
              } else if (col.type === "action") {
                val.appendChild(_buildActionBtn(row, col));
              } else {
                val.textContent = formatCellValue(row[col.key], col, row);
              }
              item.appendChild(val);
              grid.appendChild(item);
            });
            card.appendChild(grid);
            wrap.appendChild(card);
          });
        }
        scrollBox.innerHTML = "";
        scrollBox.appendChild(wrap);
        const pagerCards = _buildPagerBar(visibleRows.length, filtered.length);
        if (pagerCards) scrollBox.appendChild(pagerCards);
        return;
      }

      const rawAvailW = scrollBox.clientWidth || shell.clientWidth || 1080;
      _lastAvailW = rawAvailW;
      const vScrollReserve = (rawAvailW >= 760 && filtered.length > 8) ? 17 : 0;
      const availW = Math.max(200, rawAvailW - vScrollReserve);
      const computedWidths = computeSmartWidths(activeCols, filtered.length ? filtered : state.rows, availW);
      const colWidths = activeCols.map((c, idx) => state.manualWidths[c.key] || computedWidths[idx]);

      const table = document.createElement("table");
      table.className = "smart-table";
      const totalTableW = colWidths.reduce((a, b) => a + b, 0);
      table.style.width = totalTableW <= availW + 1 ? "100%" : `${totalTableW}px`;

      const colgroup = document.createElement("colgroup");
      colWidths.forEach((w) => {
        const cg = document.createElement("col");
        cg.style.width = `${w}px`;
        colgroup.appendChild(cg);
      });
      table.appendChild(colgroup);

      // Header
      const thead = document.createElement("thead");
      const htr = document.createElement("tr");
      activeCols.forEach((col, colIdx) => {
        const th = document.createElement("th");
        const isNum = col.type === "num" || col.type === "pct" || col.type === "bar" || col.type === "rank";
        th.className = `st-th${isNum ? " align-right" : (col.type === "checkbox" || col.type === "badge" || col.type === "select" || col.type === "action" ? " align-center" : "")}${col.type === "checkbox" ? " check-cell" : ""}${col.type === "lock_controls" ? " lock-ctrls-cell" : ""}${col.pinned ? " st-pinned" : ""}`;
        const inner = document.createElement("span");
        inner.className = "st-th-inner";
        const lbl = document.createElement("span");
        lbl.className = "st-th-lbl";
        lbl.textContent = col.label;
        inner.appendChild(lbl);

        if (col.sortable !== false && col.type !== "checkbox" && col.type !== "lock_controls" && col.type !== "action") {
          const arrow = document.createElement("span");
          arrow.className = "st-sort-arrow";
          if (state.sortKey === col.key) arrow.textContent = state.sortAsc ? "▲" : "▼";
          inner.appendChild(arrow);

          inner.addEventListener("click", () => {
            if (state.sortKey === col.key) {
              state.sortAsc = !state.sortAsc;
            } else {
              state.sortKey = col.key;
              state.sortAsc = col.type === "rank" || col.ascDefault === true;
            }
            state.visibleCount = defaultPageSize > 0 ? defaultPageSize : Infinity;
            drawTable();
          });
        }

        if (col.help) {
          th.addEventListener("mouseenter", () => showTooltip(th, col.help));
          th.addEventListener("mouseleave", hideTooltip);
        }

        th.appendChild(inner);

        // Resizer handle (drag or double-click to auto-fit)
        const resizer = document.createElement("span");
        resizer.className = "col-resizer";
        resizer.title = "Drag to resize · Double-click to auto-fit";
        resizer.addEventListener("dblclick", (e) => {
          e.stopPropagation();
          delete state.manualWidths[col.key];
          drawTable();
        });
        resizer.addEventListener("mousedown", (e) => {
          e.preventDefault();
          e.stopPropagation();
          const startX = e.clientX;
          const startW = colWidths[colIdx];
          const onMove = (mv) => {
            const nw = Math.max(42, Math.round(startW + (mv.clientX - startX)));
            state.manualWidths[col.key] = nw;
            const cEl = colgroup.children[colIdx];
            if (cEl) cEl.style.width = `${nw}px`;
          };
          const onUp = () => {
            window.removeEventListener("mousemove", onMove);
            window.removeEventListener("mouseup", onUp);
          };
          window.addEventListener("mousemove", onMove);
          window.addEventListener("mouseup", onUp);
        });
        th.appendChild(resizer);
        htr.appendChild(th);
      });
      thead.appendChild(htr);
      table.appendChild(thead);

      // Body
      const tbody = document.createElement("tbody");
      if (filtered.length === 0) {
        const etr = document.createElement("tr");
        const etd = document.createElement("td");
        etd.colSpan = activeCols.length;
        etd.className = "st-td center muted";
        etd.style.padding = "24px";
        etd.textContent = "No matching rows.";
        etr.appendChild(etd);
        tbody.appendChild(etr);
      } else {
        visibleRows.forEach((row) => {
          const extraCls = typeof opts.rowClassFn === "function" ? (opts.rowClassFn(row) || "") : "";
          const tr = document.createElement("tr");
          tr.className = `st-tr${extraCls ? ` ${extraCls}` : ""}${row.sim_modified ? " st-tr-sim" : ""}${row._dirty ? (row._dirtySim ? " st-row-sim-dirty" : " st-row-dirty") : ""}`;
          if (row.player_id != null) tr.dataset.pid = String(row.player_id);
          activeCols.forEach((col) => {
            const td = document.createElement("td");
            const raw = row[col.key];
            const isNum = col.type === "num" || col.type === "pct" || col.type === "bar" || col.type === "rank";
            td.className = `st-td${isNum ? " num" : ""}${col.type === "checkbox" || col.type === "badge" || col.type === "select" || col.type === "action" ? " center" : ""}${col.type === "checkbox" ? " check-cell" : ""}${col.type === "badge" ? " badge-cell" : ""}${col.type === "action" ? " action-cell" : ""}${col.type === "lock_controls" ? " lock-ctrls-cell" : ""}${col.type === "code" ? " code" : ""}${col.type === "player" ? " player-cell" : ""}${col.type === "schedule" ? " sched-cell" : ""}${col.pinned ? " st-pinned" : ""}`;

            if (col.grad && raw !== null && raw !== undefined) {
              const css = computeGradientCss(raw, statsMap[col.key] || {}, col.grad);
              if (css) td.setAttribute("style", css);
            }

            if (col.type === "checkbox") {
              td.appendChild(_buildCheckbox(row, col, true));
            } else if (col.type === "select") {
              td.appendChild(_buildSelect(row, col));
            } else if (col.type === "lock_controls") {
              td.appendChild(_buildLockControls(row, col));
            } else if (col.type === "badge") {
              td.appendChild(_buildBadge(row, col));
            } else if (col.type === "action") {
              td.appendChild(_buildActionBtn(row, col));
            } else if (col.type === "bar") {
              const n = Number(raw);
              const stMax = col.barMax || Math.max(1, statsMap[col.key]?.max || 100);
              const pct = Number.isFinite(n) ? Math.max(0, Math.min(100, (n / stMax) * 100)) : 0;
              const txt = formatCellValue(raw, { ...col, type: "num", decimals: col.decimals ?? 1 }, row);
              td.innerHTML = `<div class="micro-bar-cell">
                <div class="micro-bar-track"><div class="micro-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
                <span>${escapeHtml(col.suffix ? `${txt}${col.suffix}` : txt)}</span>
              </div>`;
            } else if (col.type === "schedule") {
              td.appendChild(_buildSchedule(row, col, td));
            } else if (col.type === "player") {
              const nameTxt = String(raw ?? "—");
              const teamTxt = col.teamKey && row[col.teamKey] ? String(row[col.teamKey]) : "";
              td.innerHTML = _buildPlayerHtml(row, col, true);
              td.title = teamTxt ? `${nameTxt} (${teamTxt})` : nameTxt;
            } else {
              const txt = formatCellValue(raw, col, row);
              const subTxt = (col.subKey || typeof col.subFormat === "function")
                ? (typeof col.subFormat === "function" ? col.subFormat(row[col.subKey], row) : row[col.subKey])
                : null;
              if (subTxt !== null && subTxt !== undefined && subTxt !== "" && subTxt !== "—") {
                const subCls = typeof col.subClassFn === "function" ? (col.subClassFn(row[col.subKey], row) || "") : "";
                td.innerHTML = `<span class="st-main-val">${escapeHtml(txt)}</span><span class="st-sub-val${subCls ? ` ${escapeHtml(subCls)}` : ""}">${escapeHtml(String(subTxt))}</span>`;
              } else {
                td.textContent = txt;
              }
              const tipTxt = col.tooltipKey && row[col.tooltipKey] ? String(row[col.tooltipKey]) : "";
              if (tipTxt) {
                td.classList.add("has-tip");
                bindTooltip(td, tipTxt);
              } else if (txt && txt.length > 22) {
                td.title = txt;
              }
            }

            tr.appendChild(td);
          });
          tbody.appendChild(tr);
        });
      }
      table.appendChild(tbody);
      scrollBox.innerHTML = "";
      scrollBox.appendChild(table);
      const pagerTbl = _buildPagerBar(visibleRows.length, filtered.length);
      if (pagerTbl) scrollBox.appendChild(pagerTbl);
    }

    drawTable();

    if (opts.responsiveCards !== false && typeof ResizeObserver !== "undefined") {
      let _roTimer = null;
      const ro = new ResizeObserver(() => {
        if (!shell.isConnected) {
          ro.disconnect();
          return;
        }
        if (state.viewMode !== "auto") return;
        clearTimeout(_roTimer);
        _roTimer = setTimeout(() => {
          if (!shell.isConnected || state.viewMode !== "auto") return;
          const nextMode = _resolveViewMode();
          const curW = shell.clientWidth || 0;
          if (nextMode !== _lastEffMode || (_lastEffMode === "table" && curW > 0 && Math.abs(curW - _lastAvailW) > 40)) {
            drawTable();
          }
        }, 140);
      });
      ro.observe(shell);
    }

    return { redraw: drawTable, state };
  }

  global.SmartTables = {
    render: renderSmartTable,
    escapeHtml,
    badgeClassFor,
    renderNbaBadge,
    renderTeamLogoBadge,
    renderPlayerAvatar,
    renderPlayerPortrait,
    getNbaTeamStyle,
    normalizeNbaTeamCode,
    getTeamLogoUrl,
    getPlayerPhotoUrl,
    getPlayerPortraitUrl,
    hideTooltip,
  };
})(window);
