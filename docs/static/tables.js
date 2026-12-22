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
      return Number.isFinite(n) ? `${col.signed && n > 0 ? "+" : ""}${n.toFixed(col.decimals ?? 1)}%` : "—";
    }
    if (col.type === "num" || col.type === "rank") {
      const n = Number(val);
      if (!Number.isFinite(n)) return "—";
      const d = col.decimals ?? (col.type === "rank" ? 0 : 1);
      const prefix = col.signed && n > 0 ? "+" : "";
      return `${prefix}${n.toFixed(d)}`;
    }
    return String(val);
  }

  function badgeClassFor(raw) {
    const t = String(raw || "").trim().toUpperCase();
    if (!t || t === "—" || t === "-") return "badge-slate";
    if (t === "SIM" || t === "SIM UNLOCK" || t.startsWith("SIM ")) return "badge-violet";
    if (
      t.includes("LOCK") && !t.includes("PASS") ||
      t === "SAVED" ||
      t === "MUST START" ||
      t === "ELITE" ||
      t.includes("STEAL") ||
      t === "A+" || t === "A" ||
      t === "HEALTHY" || t === "ACTIVE" || t === "SOLID HIT" || t === "SMASH"
    ) return "badge-emerald";
    if (
      t === "A-" || t === "B+" || t === "B" ||
      t === "AUTO" || t === "UPCOMING" || t === "NEW ADD" || t === "KEEP" || t === "WATCH" || t.includes("FAIR")
    ) return "badge-cyan";
    if (
      t.includes("PASS") && t.includes("LOCK") ||
      t === "OPEN" || t === "SWAP OUT" || t === "HOLD" || t === "WAIT" || t === "DTD" || t === "GTD" ||
      t === "QUESTIONABLE" || t.startsWith("INJ") || t === "B-" || t === "C+" || t === "C" || t === "PLAYED_OPEN"
    ) return "badge-amber";
    if (
      t.includes("PASS") || t === "OUT" || t === "IR" || t === "FADE" ||
      t.includes("BUST") || t.includes("MISS") || t === "D" || t === "D-" || t === "F"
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
      const alpha = 0.08 + 0.28 * Math.pow(t, 0.85);
      return n > 0
        ? `background: rgba(16, 185, 129, ${alpha.toFixed(3)}); color: #ECFDF5;`
        : `background: rgba(244, 63, 94, ${alpha.toFixed(3)}); color: #FFF1F2;`;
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
        const alpha = 0.06 + 0.14 * u;
        return `background: rgba(56, 189, 248, ${alpha.toFixed(3)}); color: #F1F5F9;`;
      }
      const u = (t - 0.5) / 0.5;
      const alpha = 0.20 + 0.16 * u;
      const r = Math.round(56 * (1 - u) + 16 * u);
      const g = Math.round(189 * (1 - u) + 185 * u);
      const b = Math.round(248 * (1 - u) + 129 * u);
      return `background: rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)}); color: #F8FAFC;`;
    }
    return "";
  }

  function computeSmartWidths(cols, rows, availPx) {
    const headerFont = "700 11px Inter, sans-serif";
    const numFont = "500 12.2px 'JetBrains Mono', monospace";
    const textFont = "500 12.5px Inter, sans-serif";
    const sampleRows = rows.slice(0, 45);

    const specs = cols.map((col) => {
      if (col.type === "checkbox") {
        return { min: 52, ideal: 56, max: 64, flex: 0 };
      }
      if (col.type === "select") {
        return {
          min: col.minWidth || 92,
          ideal: col.idealWidth || 106,
          max: col.maxWidth || 128,
          flex: 0,
        };
      }
      const hdrW = measureTextPx(String(col.label || "").toUpperCase(), headerFont) + 32;
      const cFont = (col.type === "num" || col.type === "pct" || col.type === "rank" || col.type === "code") ? numFont : textFont;
      let maxValW = 0;
      for (const r of sampleRows) {
        let disp = formatCellValue(r[col.key], col, r);
        if (col.teamKey && r[col.teamKey]) disp += ` ${r[col.teamKey]} `;
        const w = measureTextPx(disp, cFont);
        if (w > maxValW) maxValW = w;
      }

      if (col.type === "rank") {
        const w = Math.max(54, Math.ceil(Math.max(hdrW, maxValW + 18)));
        return { min: w, ideal: w, max: Math.max(w, 72), flex: 0 };
      }
      if (col.type === "code") {
        const w = Math.max(54, Math.ceil(Math.max(hdrW, maxValW + 20)));
        return { min: w, ideal: Math.min(w + 4, 110), max: 128, flex: 0.08 };
      }
      if (col.type === "num" || col.type === "pct") {
        const w = Math.max(54, Math.ceil(Math.max(hdrW, maxValW + 22)));
        return { min: w, ideal: Math.min(w + 6, 132), max: 165, flex: 0.12 };
      }
      if (col.type === "bar") {
        const w = Math.max(96, Math.ceil(Math.max(hdrW, maxValW + 64)));
        return { min: 92, ideal: Math.min(w, 136), max: 170, flex: 0.20 };
      }
      if (col.type === "badge") {
        const w = Math.max(68, Math.ceil(Math.max(hdrW, maxValW + 28)));
        return { min: 64, ideal: Math.min(w, 165), max: 195, flex: 0.15 };
      }
      if (col.type === "player" || col.pinned) {
        const w = Math.max(158, Math.min(250, Math.ceil(Math.max(hdrW, maxValW + 30))));
        return { min: 148, ideal: w, max: 360, flex: 1.0 };
      }
      if (col.type === "schedule") {
        return { min: 185, ideal: 235, max: 380, flex: 1.5 };
      }
      // Flexible context/note column
      const w = Math.max(96, Math.min(260, Math.ceil(Math.max(hdrW, maxValW + 22))));
      return { min: 88, ideal: w, max: 480, flex: 1.35 };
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
    }
    return widths;
  }

  // Tooltip controller bound cleanly once
  let _ttEl = null;
  function getTooltipEl() {
    if (!_ttEl) _ttEl = document.getElementById("floating-tooltip");
    return _ttEl;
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
    const el = getTooltipEl();
    if (!el) return;
    el.classList.remove("visible");
    el.setAttribute("aria-hidden", "true");
  }

  function renderSmartTable(opts) {
    const container = typeof opts.container === "string"
      ? document.querySelector(opts.container)
      : opts.container;
    if (!container) return null;

    const state = {
      rows: Array.isArray(opts.rows) ? opts.rows : [],
      allCols: opts.columns || [],
      showAllCols: Boolean(opts.initialShowAll),
      search: "",
      presetIdx: opts.defaultPresetIdx ?? 0,
      sortKey: opts.defaultSort ? opts.defaultSort.key : null,
      sortAsc: opts.defaultSort ? Boolean(opts.defaultSort.asc) : true,
      filters: {},
      manualWidths: {},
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

    const rowCountSpan = document.createElement("span");
    rowCountSpan.className = "st-row-count";
    tbRight.appendChild(rowCountSpan);

    toolbar.appendChild(tbLeft);
    toolbar.appendChild(tbRight);

    const scrollBox = document.createElement("div");
    scrollBox.className = "smart-table-scroll";

    shell.appendChild(toolbar);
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

    function drawTable() {
      const activeCols = state.allCols.filter((c) => !c.optional || state.showAllCols);

      // Filter rows
      let filtered = state.rows.filter((r) => {
        for (const [fk, fv] of Object.entries(state.filters)) {
          if (fv && String(r[fk] ?? "") !== fv) return false;
        }
        if (state.search) {
          const hay = activeCols
            .map((c) => `${r[c.key] ?? ""} ${c.teamKey ? (r[c.teamKey] ?? "") : ""}`)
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

      rowCountSpan.textContent = `${filtered.length}/${state.rows.length} rows`;

      // Column statistics for gradients / bars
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

      const availW = scrollBox.clientWidth || shell.clientWidth || 1080;
      const computedWidths = computeSmartWidths(activeCols, filtered.length ? filtered : state.rows, availW);
      const colWidths = activeCols.map((c, idx) => state.manualWidths[c.key] || computedWidths[idx]);

      const table = document.createElement("table");
      table.className = "smart-table";
      const totalTableW = colWidths.reduce((a, b) => a + b, 0);
      table.style.width = `${Math.max(totalTableW, availW)}px`;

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
        th.className = `st-th${isNum ? " align-right" : (col.type === "checkbox" || col.type === "badge" || col.type === "select" ? " align-center" : "")}${col.pinned ? " st-pinned" : ""}`;
        const inner = document.createElement("span");
        inner.className = "st-th-inner";
        const lbl = document.createElement("span");
        lbl.className = "st-th-lbl";
        lbl.textContent = col.label;
        inner.appendChild(lbl);

        if (col.sortable !== false && col.type !== "checkbox") {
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
        filtered.forEach((row) => {
          const tr = document.createElement("tr");
          tr.className = `st-tr${row.sim_modified ? " st-tr-sim" : ""}${row._dirty ? (row._dirtySim ? " st-row-sim-dirty" : " st-row-dirty") : ""}`;
          if (row.player_id != null) tr.dataset.pid = String(row.player_id);
          activeCols.forEach((col) => {
            const td = document.createElement("td");
            const raw = row[col.key];
            const isNum = col.type === "num" || col.type === "pct" || col.type === "bar" || col.type === "rank";
            td.className = `st-td${isNum ? " num" : ""}${col.type === "checkbox" || col.type === "badge" || col.type === "select" ? " center" : ""}${col.type === "code" ? " code" : ""}${col.type === "player" ? " player-cell" : ""}${col.type === "schedule" ? " sched-cell" : ""}${col.pinned ? " st-pinned" : ""}`;

            if (col.grad && raw !== null && raw !== undefined) {
              const css = computeGradientCss(raw, statsMap[col.key] || {}, col.grad);
              if (css) td.setAttribute("style", css);
            }

            if (col.type === "checkbox") {
              const cb = document.createElement("input");
              cb.type = "checkbox";
              cb.className = "st-checkbox";
              cb.checked = Boolean(raw);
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
              td.appendChild(cb);
            } else if (col.type === "select") {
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
              td.appendChild(sel);
            } else if (col.type === "badge") {
              const txt = raw === null || raw === undefined || raw === "" ? "—" : String(raw);
              const sp = document.createElement("span");
              const tipTxt = col.tooltipKey && row[col.tooltipKey] ? String(row[col.tooltipKey]) : "";
              sp.className = `badge ${badgeClassFor(txt)}${tipTxt ? " has-tip" : ""}`;
              sp.textContent = txt;
              if (tipTxt) {
                sp.addEventListener("mouseenter", () => showTooltip(sp, tipTxt));
                sp.addEventListener("mouseleave", hideTooltip);
              }
              td.appendChild(sp);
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
                td.addEventListener("mouseenter", () => showTooltip(td, tipTxt));
                td.addEventListener("mouseleave", hideTooltip);
              }
              td.appendChild(wrap);
            } else if (col.type === "player") {
              const nameTxt = String(raw ?? "—");
              const teamTxt = col.teamKey && row[col.teamKey] ? String(row[col.teamKey]) : "";
              td.innerHTML = `${escapeHtml(nameTxt)}${teamTxt ? `<span class="team-tag">${escapeHtml(teamTxt)}</span>` : ""}`;
              td.title = teamTxt ? `${nameTxt} (${teamTxt})` : nameTxt;
            } else {
              const txt = formatCellValue(raw, col, row);
              td.textContent = txt;
              const tipTxt = col.tooltipKey && row[col.tooltipKey] ? String(row[col.tooltipKey]) : "";
              if (tipTxt) {
                td.classList.add("has-tip");
                td.addEventListener("mouseenter", () => showTooltip(td, tipTxt));
                td.addEventListener("mouseleave", hideTooltip);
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
    }

    drawTable();
    return { redraw: drawTable, state };
  }

  global.SmartTables = {
    render: renderSmartTable,
    escapeHtml,
    badgeClassFor,
  };
})(window);
