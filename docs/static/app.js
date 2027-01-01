/* Sleeper NBA Lock-In Pro Dashboard — SPA Controller */
(function () {
  "use strict";

  const {
    render: renderTable,
    escapeHtml,
    badgeClassFor,
    renderNbaBadge,
    renderTeamLogoBadge,
    renderPlayerAvatar,
    renderPlayerPortrait,
    getNbaTeamStyle,
  } = window.SmartTables;

  function shortInitialSurname(name) {
    const parts = String(name || "").trim().split(/\s+/).filter(Boolean);
    if (!parts.length) return "";
    if (parts.length === 1) return parts[0];
    const last = parts[parts.length - 1];
    const suffix = /^(jr\.?|sr\.?|ii|iii|iv|v)$/i.test(last) && parts.length >= 2;
    const surname = suffix ? `${parts[parts.length - 2]} ${last}` : last;
    return `${parts[0][0]}. ${surname}`;
  }

  function splitHeroName(name) {
    const parts = String(name || "").trim().split(/\s+/).filter(Boolean);
    if (!parts.length) return { first: "", last: "" };
    if (parts.length === 1) return { first: "", last: parts[0] };
    return { first: parts[0], last: parts.slice(1).join(" ") };
  }

  const CK_LOCK_SVG = '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>';
  const CK_UNLOCK_SVG = '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 7.6-1.7"/></svg>';
  const CK_REFRESH_SVG = '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12a9 9 0 0 1-15.4 6.4L3 16"/><path d="M3 21v-5h5"/><path d="M3 12a9 9 0 0 1 15.4-6.4L21 8"/><path d="M21 3v5h-5"/></svg>';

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
  const Charts = window.ProCharts;
  const IS_STATIC = Boolean(window.LOCKIN_STATIC_MODE);
  const DEFAULT_ACTIONS_URL = "https://github.com/juretaka/sleeper-nba-lockin-ml/actions/workflows/daily_update.yml";
  const STATIC_LOCK_TIP = "Static GitHub Pages snapshot — run locally (sleeper-lockin serve) to save locks & re-simulate";
  const LOCK_INTERACTIVE_SELECTOR = ".sim-lock-btn, .whatif-lock-btn, .slot-chip-btn, .apply-plan-btn, .sim-plan-btn, .st-checkbox, .st-cell-select, .lock-clear-btn, .lock-mode-btn, .lock-save-btn, .lock-discard-btn, .lock-sim-run-btn, #sim-commit-btn, #sim-discard-btn, .sim-revert-chip-btn";

  const SIM_COMPARE_COLORS = ["#38BDF8", "#60A5FA", "#31CF8E", "#F59E0B", "#FB7185", "#2DD4BF", "#F97316", "#93C5FD"];
  const ALLOWED_SIM_WORLDS = [600, 1500, 3000, 5000, 10000];
  function _readSavedSimWorlds() {
    try {
      const raw = Number(localStorage.getItem("sleeper_lockin:sim_worlds") || 1500);
      if (ALLOWED_SIM_WORLDS.includes(raw)) return raw;
    } catch (_) {
      // ignore storage errors
    }
    return 1500;
  }
  const initialSimWorlds = _readSavedSimWorlds();

  const state = {
    leagueId: null,
    user: null,
    homeUser: null,
    sleeperUsername: "",
    hasSavedPrefs: false,
    onboardingPrompted: false,
    week: 0,
    liveWeek: null,
    maxWeek: 24,
    staticManifest: null,
    bootstrap: null,
    simWorlds: initialSimWorlds,
    hub: "gameday",
    movesSub: "waivers",
    leagueSub: "matchups",
    insightsSub: "history",
    activeTab: "gameday",
    gdSubTab: "court",
    gdCourtSide: "my",
    gdSelectedPid: null,
    gdSelectedSide: "my",
    gdDeskChartTab: "traj",
    gdPlanDay: null,
    gdPickedGameByPid: {},
    gdRosterSide: "my",
    gdActivePlanIdx: 0,
    gdPlansExpanded: false,
    _revalidatingKeys: {},
    gdDismissedOppNudge: false,
    gdDecisionFilter: "open",
    gdExpandedPids: {},
    myLocks: {},
    oppLocks: {},
    lockMode: "save",
    savedLockState: {
      myLocks: {},
      oppLocks: {},
      mySlots: {},
      oppSlots: {},
      myScores: {},
      oppScores: {},
      myLabels: {},
      oppLabels: {},
    },
    saveDraft: null,
    simDraft: null,
    simAppliedDraft: null,
    simMatchupData: null,
    simHistory: [],
    simHistorySeq: 0,
    simActiveId: null,
    simCompareOpen: false,
    simExpandedIds: {},
    simOverlayIds: {},
    simScenariosScope: null,
    simHydratingKey: null,
    lastRenderedGameDayData: null,
    activeTableRows: { my: [], opp: [] },
    myRosterId: null,
    oppRosterId: null,
    simBusy: false,
    gamedaySeq: 0,
    cache: {},
    // Tab-specific UI states
    muSubTab: "scoreboard",
    recapSubTab: "awards",
    recapPlayerBoard: "top_fpts",
    recapPlayerScope: "week",
    recapOwnerFilter: "all",
    recapWeek: null,
    guideSubTab: "overview",
    histSubTab: "trends",
    draftSubTab: "cards",
    guideDayIdx: 0,
    guideScope: "action",
    waiverPos: "All",
    waiverLens: "short",
    waiverUpgradesOnly: false,
    tradeSubTab: "builder",
    tradeMobileSide: "my",
    tradeLensHealthy: false,
    tradePartner: null,
    tradeGiveA: new Set(),
    tradeGiveB: new Set(),
    tradeHealthPct: {},
    tradeResult: null,
    rankingsHealthy: false,
    histSeason: "current",
    histPlayoffs: false,
    histMetric: "cum_allplay_pct",
    histQuadMode: "skill",
    optRankMode: "roster",
    compareRosterIds: [],
    histMatrixMode: "actual",
    draftLens: "combined",
    draftCurveX: "pick",
    draftRoundMax: null,
    draftManagerFilter: "",
    draftVerdictFilter: "",
    simConfig: {
      canonical_slot_sims: initialSimWorlds,
      dp_sims: 40000,
      season_sims: 10000,
      model_version: "v6.2",
      n_features: 41,
    },
  };

  function showToast(msg, isErr = false) {
    const c = document.getElementById("toast-container");
    if (!c) return;
    const el = document.createElement("div");
    el.className = `toast${isErr ? " err" : ""}`;
    el.textContent = msg;
    c.appendChild(el);
    setTimeout(() => { el.remove(); }, 3800);
  }

  let _lastRetryFn = null;

  function showErrorBanner(msg, retryFn = null, linkOpts = null) {
    const banner = document.getElementById("global-error-banner");
    const txt = document.getElementById("error-banner-text");
    const retryBtn = document.getElementById("error-retry-btn");
    const actionsEl = banner ? banner.querySelector(".error-banner-actions") : null;
    if (!banner || !txt) return;
    _lastRetryFn = typeof retryFn === "function" ? retryFn : null;
    txt.textContent = msg;
    const prevLink = banner.querySelector("#error-link-btn");
    if (prevLink) prevLink.remove();
    const prevFastRetry = banner.querySelector("#error-fast-retry-btn");
    if (prevFastRetry) prevFastRetry.remove();
    if (linkOpts && linkOpts.href && actionsEl) {
      const a = document.createElement("a");
      a.id = "error-link-btn";
      a.className = "btn btn-sm btn-primary error-banner-link";
      a.href = String(linkOpts.href);
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = String(linkOpts.label || "Open in Browser to Sign In");
      actionsEl.insertBefore(a, actionsEl.firstChild);
    }
    const isTimeoutOrNet = /timed out|took longer|connection|cannot reach|http 50[0234]|http 429/i.test(String(msg || ""));
    if (_lastRetryFn && !IS_STATIC && state.simWorlds > 1500 && isTimeoutOrNet && actionsEl) {
      const fastBtn = document.createElement("button");
      fastBtn.id = "error-fast-retry-btn";
      fastBtn.type = "button";
      fastBtn.className = "btn btn-sm btn-ghost";
      fastBtn.textContent = "Retry at 1,500 worlds";
      fastBtn.addEventListener("click", () => {
        const fn = _lastRetryFn;
        state.simWorlds = 1500;
        state.simConfig = { ...state.simConfig, canonical_slot_sims: 1500 };
        const simSel = document.getElementById("sim-worlds-select");
        if (simSel) simSel.value = "1500";
        try { localStorage.setItem("sleeper_lockin:sim_worlds", "1500"); } catch (_) {}
        if (window.LockInAuth && window.LockInAuth.isSignedIn()) {
          window.LockInAuth.saveUserPrefs({
            leagueId: state.leagueId,
            username: state.user || "",
            sleeperUsername: state.sleeperUsername || "",
            simWorlds: 1500,
          }).catch(() => {});
        }
        state.cache = {};
        clearErrorBanner();
        showToast("Switched to 1,500 simulation worlds for faster response.");
        if (typeof fn === "function") fn();
      });
      actionsEl.insertBefore(fastBtn, retryBtn || actionsEl.firstChild);
    }
    if (retryBtn) retryBtn.classList.toggle("hidden", !_lastRetryFn);
    banner.classList.remove("hidden");
  }

  function clearErrorBanner() {
    const banner = document.getElementById("global-error-banner");
    if (banner) {
      banner.classList.add("hidden");
      const prevLink = banner.querySelector("#error-link-btn");
      if (prevLink) prevLink.remove();
      const prevFastRetry = banner.querySelector("#error-fast-retry-btn");
      if (prevFastRetry) prevFastRetry.remove();
    }
    _lastRetryFn = null;
  }

  async function _getAuthHeaders(forceRefresh = false) {
    if (window.LockInAuth && typeof window.LockInAuth.getAuthHeaders === "function") {
      try {
        return await window.LockInAuth.getAuthHeaders(Boolean(forceRefresh));
      } catch (_) {
        return {};
      }
    }
    return {};
  }

  async function _requireSignInForAction(actionLabel = "save changes") {
    if (!window.LockInAuth || !window.LockInAuth.isEnabled() || window.LockInAuth.isSignedIn()) {
      return true;
    }
    const res = await window.LockInAuth.signIn();
    if (res && res.ok) return true;
    const msg = (res && res.message) || `Sign in with Google to ${actionLabel}.`;
    const linkOpts = res && res.openInBrowserUrl
      ? { href: res.openInBrowserUrl, label: "Open in Browser to Sign In" }
      : null;
    showErrorBanner(msg, null, linkOpts);
    showToast(msg, true);
    return false;
  }

  function friendlyErrorMessage(err) {
    if (!err) return "Unknown error occurred.";
    const cause = err.cause || null;
    const errName = (err && err.name) || "";
    const causeName = (cause && cause.name) || "";
    if (errName === "TimeoutError" || errName === "AbortError" || causeName === "TimeoutError" || causeName === "AbortError") {
      return "Analytics computation took longer than expected and timed out. Completed runs are cached on the server, so Retry is often instant.";
    }
    const raw = String((cause && cause.message) || err.message || err);
    if (
      err instanceof TypeError ||
      cause instanceof TypeError ||
      /failed to fetch|networkerror|load failed/i.test(raw)
    ) {
      const host = String(window.location.hostname || "").toLowerCase();
      if (host === "localhost" || host === "127.0.0.1") {
        return "Cannot reach local server (http://127.0.0.1:8050). Make sure `.venv\\Scripts\\sleeper-lockin.exe serve` is running, then click Retry.";
      }
      return "Connection dropped while waiting for the analytics server (common if your phone locked or switched tabs). Completed results are cached, so click Retry for an instant load.";
    }
    return String(err.message || err);
  }

  async function _parseFetchError(res, ctx = {}) {
    const rawTxt = await res.text();
    let parsed = null;
    let detail = rawTxt || res.statusText || "Request failed";
    try {
      parsed = JSON.parse(rawTxt);
      if (parsed && parsed.detail) {
        detail = typeof parsed.detail === "string" ? parsed.detail : JSON.stringify(parsed.detail);
      }
    } catch (_) {
      // ignore non-JSON body
    }
    const reqId = (res.headers && typeof res.headers.get === "function" && res.headers.get("x-request-id"))
      || (parsed && parsed.request_id)
      || "";
    console.error("[LockIn API Error]", {
      method: ctx.method || "",
      url: ctx.url || res.url || "",
      status: res.status,
      requestId: reqId || null,
      detail,
    });
    const refTag = reqId && (res.status === 401 || res.status >= 500) ? ` [ref ${reqId}]` : "";
    return `HTTP ${res.status}: ${detail}${refTag}`;
  }

  const ACTION_PROFILES = {
    matchup: {
      title: "Simulating Week Matchup",
      estMs: 3600,
      stages: [
        "Loading Sleeper snapshot & NBA schedule...",
        "Computing v6.2 Minutes x Efficiency projections...",
        "Running 1,500 correlated Lock-In worlds (40,000 DP trials)...",
        "Solving collision-free holistic lock plans...",
      ],
    },
    lock: {
      title: "Saving Lock & Re-Simulating",
      estMs: 2600,
      stages: [
        "Persisting lock state & slot assignment...",
        "Re-optimizing remaining starter slots...",
        "Updating Win Odds & uncertainty range...",
      ],
    },
    simulate: {
      title: "Simulating What-If Locks (Not Saved)",
      estMs: 2600,
      stages: [
        "Applying temporary lock overrides in memory...",
        "Re-optimizing remaining starter slots...",
        "Computing Win%, EV, Floor/Ceiling & SD deltas...",
      ],
    },
    league_matchups: {
      title: "Simulating All League Matchups",
      estMs: 5000,
      stages: [
        "Predicting remaining games across all rosters...",
        "Applying saved locks across league teams...",
        "Computing pairwise H2H & All-Play odds...",
      ],
    },
    guide: {
      title: "Building Weekly Gameplan",
      estMs: 4200,
      stages: [
        "Scoring positional strength vs league...",
        "Evaluating day-by-day NBA slate...",
        "Rendering matchup posture & cutoffs...",
      ],
    },
    waivers: {
      title: "Evaluating Waiver Swaps",
      estMs: 5500,
      stages: [
        "Filtering top active free agents...",
        "Solving bipartite roster swap upgrades...",
        "Simulating H2H Win% & Next-Wk carryover...",
      ],
    },
    trade: {
      title: "Calculating ROS & Trade Value",
      estMs: 4000,
      stages: [
        "Projecting rest-of-season + Playoff Wks 22-24...",
        "Backfilling uneven trades at waiver replacement...",
      ],
    },
    rankings: {
      title: "Simulating Season & Playoffs",
      estMs: 4500,
      stages: [
        "Projecting remaining regular-season weeks...",
        "Simulating 10,000 playoff brackets & title odds...",
      ],
    },
    history: {
      title: "Auditing Manager History",
      estMs: 3800,
      stages: [
        "Loading multi-season Sleeper matchups...",
        "Computing Round-Robin All-Play & Luck...",
        "Solving Full-Roster Slot Oracle rankings...",
      ],
    },
    draft: {
      title: "Analyzing Draft & ADP Value",
      estMs: 3200,
      stages: [
        "Fitting isotonic pick value curve...",
        "Separating Injury Drag vs Healthy Talent...",
      ],
    },
    backtest: {
      title: "Running Walk-Forward Backtest",
      estMs: 22000,
      stages: [
        "Building causal historical game features...",
        "Training Stage-1 Minutes & Stage-2 Efficiency...",
        "Evaluating conformal 68% coverage & DP edge...",
      ],
    },
    refresh: {
      title: "Syncing Live Sleeper & ESPN Data",
      estMs: 16000,
      stages: [
        "Fetching latest NBA boxscores from ESPN...",
        "Refreshing Sleeper rosters & transactions...",
        "Updating Vegas O/U totals & injury statuses...",
      ],
    },
    recap: {
      title: "Building Weekly Recap & Top Players",
      estMs: 1200,
      stages: [
        "Aggregating Sleeper locked scores & NBA boxscores...",
        "Computing Most Improved, Busts & Lock-In Oracle...",
        "Compiling Awards & Season Highs...",
      ],
    },
  };

  let _progressSeq = 0;
  let _progressActiveId = 0;
  let _progressTabId = null;
  let _progressProfileKey = null;
  const GLOBAL_PROGRESS_PROFILES = new Set(["lock", "lock_save", "simulate", "refresh"]);
  let _progressTimer = null;
  let _progressHideTimer = null;
  let _progressOverrideStage = null;
  let _perfScale = 1.0;

  function _profileKeyFromUrl(url) {
    const u = String(url || "");
    if (u.includes("/api/refresh")) return "refresh";
    if (u.includes("/api/backtest/run")) return "backtest";
    if (u.includes("/api/league/recap")) return "recap";
    if (u.includes("/api/league/matchups")) return "league_matchups";
    if (u.includes("/api/matchup")) return "matchup";
    if (u.includes("/api/locks")) return "lock";
    if (u.includes("/api/guide")) return "guide";
    if (u.includes("/api/waivers")) return "waivers";
    if (u.includes("/api/ros") || u.includes("/api/trade")) return "trade";
    if (u.includes("/api/rankings")) return "rankings";
    if (u.includes("/api/history")) return "history";
    if (u.includes("/api/draft")) return "draft";
    return null;
  }

  function _baseSimEstMs(profileKey, worlds = state.simWorlds) {
    const prof = ACTION_PROFILES[profileKey];
    const baseMs = (prof && prof.estMs) || 4000;
    if (["matchup", "lock", "simulate", "league_matchups", "guide", "waivers"].includes(profileKey)) {
      return Math.max(1500, Math.round(baseMs * (Number(worlds || 1500) / 1500)));
    }
    return baseMs;
  }

  function _simEstMs(profileKey, worlds = state.simWorlds) {
    return Math.max(1500, Math.round(_baseSimEstMs(profileKey, worlds) * _perfScale));
  }

  function _recordLatency(profileKey, elapsedMs) {
    if (!profileKey || !["matchup", "lock", "simulate", "league_matchups", "guide", "waivers"].includes(profileKey)) {
      return;
    }
    // Skip fast cache hits so EMA tracks real server compute speed
    if (elapsedMs <= 1500) return;
    const base = _baseSimEstMs(profileKey, state.simWorlds);
    const ratio = Math.max(0.5, Math.min(4.0, elapsedMs / Math.max(1000, base)));
    _perfScale = Math.max(0.5, Math.min(4.0, _perfScale * 0.6 + ratio * 0.4));
  }

  function setActionProgressStage(token, msg) {
    if (!token || _progressActiveId !== token) return;
    _progressOverrideStage = msg ? String(msg) : null;
    const stageEl = document.getElementById("ap-stage");
    if (stageEl && _progressOverrideStage) {
      stageEl.textContent = _progressOverrideStage;
    }
  }

  function _simCounterText(profileKey, pct, isFinal = false) {
    const sc = state.simConfig || {};
    const slotSims = Number(state.simWorlds || sc.canonical_slot_sims || 1500);
    const dpSims = Number(sc.dp_sims || 40000);
    const seasonSims = Number(sc.season_sims || 10000);
    const nTeams = Number((state.bootstrap && state.bootstrap.num_teams) || 10);
    const frac = isFinal ? 1 : Math.min(0.96, Math.max(0.05, pct / 98));
    if (profileKey === "matchup" || profileKey === "lock" || profileKey === "simulate") {
      const curW = Math.round(slotSims * frac);
      return `⚡ ${curW.toLocaleString()} / ${slotSims.toLocaleString()} correlated worlds · ${dpSims.toLocaleString()} DP trials`;
    }
    if (profileKey === "league_matchups") {
      const totW = nTeams * slotSims;
      const curW = Math.round(totW * frac);
      return `⚡ ${curW.toLocaleString()} / ${totW.toLocaleString()} team-week worlds (${nTeams} × ${slotSims.toLocaleString()})`;
    }
    if (profileKey === "guide" || profileKey === "waivers") {
      const curW = Math.round(slotSims * frac);
      return `⚡ ${curW.toLocaleString()} / ${slotSims.toLocaleString()} correlated H2H worlds`;
    }
    if (profileKey === "rankings") {
      const curS = Math.round(seasonSims * frac);
      return `⚡ ${curS.toLocaleString()} / ${seasonSims.toLocaleString()} playoff simulations`;
    }
    if (profileKey === "backtest") {
      const totG = 21692;
      const curG = Math.round(totG * frac);
      return `⚡ ${curG.toLocaleString()} / ${totG.toLocaleString()} out-of-sample games`;
    }
    return "";
  }

  function startActionProgress(profileKey, tabId = state.activeTab) {
    const prof = ACTION_PROFILES[profileKey];
    if (!prof) return 0;
    const bar = document.getElementById("global-progress-bar");
    const titleEl = document.getElementById("ap-title");
    const stageEl = document.getElementById("ap-stage");
    const simsEl = document.getElementById("ap-sims");
    const pctEl = document.getElementById("ap-pct");
    const etaEl = document.getElementById("ap-eta");
    const fillEl = document.getElementById("ap-fill");
    if (!bar || !fillEl) return 0;

    if (_progressTimer) { clearInterval(_progressTimer); _progressTimer = null; }
    if (_progressHideTimer) { clearTimeout(_progressHideTimer); _progressHideTimer = null; }

    const token = ++_progressSeq;
    _progressActiveId = token;
    _progressTabId = tabId || null;
    _progressProfileKey = profileKey;
    _progressOverrideStage = null;
    bar.dataset.profileKey = profileKey;
    const startMs = performance.now();
    const estMs = Math.max(1200, _simEstMs(profileKey, state.simWorlds));
    const slotCountTxt = Number(state.simWorlds || 1500).toLocaleString();
    const stages = profileKey === "matchup"
      ? [
          "Loading Sleeper snapshot & NBA schedule...",
          "Computing v6.2 Minutes x Efficiency projections...",
          `Running ${slotCountTxt} correlated Lock-In worlds (40,000 DP trials)...`,
          "Solving collision-free holistic lock plans...",
        ]
      : (prof.stages || ["Working..."]);

    const isGlobal = GLOBAL_PROGRESS_PROFILES.has(profileKey);
    const shouldShow = isGlobal || !_progressTabId || state.activeTab === _progressTabId;
    bar.classList.toggle("is-blocking", isGlobal);
    bar.classList.toggle("hidden", !shouldShow);
    if (titleEl) titleEl.textContent = prof.title;

    const tick = () => {
      if (_progressActiveId !== token) return;
      const visibleNow = isGlobal || !_progressTabId || state.activeTab === _progressTabId;
      bar.classList.toggle("hidden", !visibleNow);
      if (!visibleNow) return;
      const elapsed = performance.now() - startMs;
      // Smooth asymptotic progress toward 94% so it never stalls at 99% prematurely
      const pct = Math.min(94, Math.max(6, Math.round(95 * (1 - Math.exp(-elapsed / (estMs * 0.48))))));
      const remSec = Math.max(0.2, (estMs - elapsed) / 1000);
      const stIdx = Math.min(stages.length - 1, Math.floor((pct / 95) * stages.length));
      if (stageEl) stageEl.textContent = _progressOverrideStage || stages[stIdx];
      if (simsEl) {
        const sTxt = _simCounterText(profileKey, pct, false);
        simsEl.textContent = sTxt;
        simsEl.classList.toggle("hidden", !sTxt);
      }
      if (pctEl) pctEl.textContent = `${pct}%`;
      if (etaEl) etaEl.textContent = elapsed < estMs ? `~${remSec.toFixed(1)}s left` : `${(elapsed / 1000).toFixed(1)}s elapsed`;
      fillEl.style.width = `${pct}%`;
    };
    tick();
    _progressTimer = setInterval(tick, 120);
    return token;
  }

  function finishActionProgress(token, isErr = false) {
    if (!token || _progressActiveId !== token) return;
    if (_progressTimer) { clearInterval(_progressTimer); _progressTimer = null; }
    _progressOverrideStage = null;
    const bar = document.getElementById("global-progress-bar");
    const stageEl = document.getElementById("ap-stage");
    const simsEl = document.getElementById("ap-sims");
    const pctEl = document.getElementById("ap-pct");
    const etaEl = document.getElementById("ap-eta");
    const fillEl = document.getElementById("ap-fill");
    if (!bar || !fillEl) return;

    fillEl.style.width = "100%";
    if (pctEl) pctEl.textContent = isErr ? "Error" : "100%";
    if (stageEl && !isErr) stageEl.textContent = "Complete";
    if (simsEl && !isErr && bar.dataset.profileKey) {
      const doneTxt = _simCounterText(bar.dataset.profileKey, 100, true);
      if (doneTxt) simsEl.textContent = doneTxt;
    }
    if (etaEl) etaEl.textContent = "";

    _progressHideTimer = setTimeout(() => {
      if (_progressActiveId === token) {
        bar.classList.add("hidden");
        if (simsEl) { simsEl.classList.add("hidden"); simsEl.textContent = ""; }
        fillEl.style.width = "0%";
      }
    }, 320);
  }

  function resolveStaticDataUrl(url) {
    const parsed = new URL(String(url || ""), window.location.origin);
    const path = parsed.pathname;
    const p = parsed.searchParams;
    if (path === "/api/bootstrap") return "./data/bootstrap.json";
    if (path === "/api/matchup") return "./data/matchup.json";
    if (path === "/api/league/recap") return "./data/weekly_recap.json";
    if (path === "/api/league/matchups") return "./data/league_matchups.json";
    if (path === "/api/guide") return "./data/guide.json";
    if (path === "/api/waivers") return "./data/waivers.json";
    if (path === "/api/ros") return "./data/ros.json";
    if (path === "/api/rankings") {
      return p.get("healthy_only") === "true" ? "./data/rankings_healthy.json" : "./data/rankings_adj.json";
    }
    if (path === "/api/history") {
      const season = (p.get("season") || "current").replace(/[^a-zA-Z0-9_-]/g, "") || "current";
      const po = p.get("include_playoffs") === "true" ? "po" : "reg";
      const key = `${season}_${po}`;
      const allowed = state.staticManifest && Array.isArray(state.staticManifest.history_keys)
        ? state.staticManifest.history_keys
        : null;
      if (allowed && !allowed.includes(key)) {
        return `./data/history_${allowed[0] || "current_reg"}.json`;
      }
      return `./data/history_${key}.json`;
    }
    if (path === "/api/draft") return "./data/draft.json";
    if (path === "/api/backtest") return "./data/backtest.json";
    return null;
  }

  function _slotAcceptsPositions(slot, positions) {
    const posSet = new Set((positions || []).map((x) => String(x).toUpperCase()));
    const s = String(slot || "").toUpperCase();
    if (s === "UTIL") return true;
    if (s === "G") return posSet.has("PG") || posSet.has("SG") || posSet.has("G");
    if (s === "F") return posSet.has("SF") || posSet.has("PF") || posSet.has("F");
    return posSet.has(s);
  }

  function _maxWeightBipartiteMatch(slots, candidates) {
    // Exact maximum-weight matching (SPFA successive shortest augmenting path)
    // Nodes: 0 = SRC, 1..S = slots, S+1..S+P = candidates, S+P+1 = SINK
    const S = slots.length;
    const P = candidates.length;
    const SRC = 0;
    const SINK = S + P + 1;
    const N = SINK + 1;
    const adj = Array.from({ length: N }, () => []);
    const addEdge = (u, v, cap, cost) => {
      const a = { to: v, rev: adj[v].length, cap, cost };
      const b = { to: u, rev: adj[u].length, cap: 0, cost: -cost };
      adj[u].push(a);
      adj[v].push(b);
    };
    for (let i = 0; i < S; i++) {
      addEdge(SRC, 1 + i, 1, 0);
      for (let j = 0; j < P; j++) {
        if (_slotAcceptsPositions(slots[i], candidates[j].positions)) {
          addEdge(1 + i, 1 + S + j, 1, -candidates[j].wk);
        }
      }
    }
    for (let j = 0; j < P; j++) {
      addEdge(1 + S + j, SINK, 1, 0);
    }

    let totalWk = 0;
    let totalPo = 0;
    const matched = [];
    for (let flow = 0; flow < S; flow++) {
      const dist = new Float64Array(N).fill(Infinity);
      const inQ = new Uint8Array(N);
      const prevN = new Int32Array(N).fill(-1);
      const prevE = new Int32Array(N).fill(-1);
      dist[SRC] = 0;
      const q = [SRC];
      inQ[SRC] = 1;
      for (let head = 0; head < q.length; head++) {
        const u = q[head];
        inQ[u] = 0;
        for (let ei = 0; ei < adj[u].length; ei++) {
          const e = adj[u][ei];
          if (e.cap <= 0) continue;
          const nd = dist[u] + e.cost;
          if (nd + 1e-9 < dist[e.to]) {
            dist[e.to] = nd;
            prevN[e.to] = u;
            prevE[e.to] = ei;
            if (!inQ[e.to]) {
              q.push(e.to);
              inQ[e.to] = 1;
            }
          }
        }
      }
      if (!Number.isFinite(dist[SINK]) || dist[SINK] >= 0) break;
      let cur = SINK;
      while (cur !== SRC) {
        const p = prevN[cur];
        const ei = prevE[cur];
        const e = adj[p][ei];
        e.cap -= 1;
        adj[cur][e.rev].cap += 1;
        cur = p;
      }
    }
    for (let i = 0; i < S; i++) {
      for (const e of adj[1 + i]) {
        if (e.to >= 1 + S && e.to < 1 + S + P && e.cap === 0) {
          const cand = candidates[e.to - (1 + S)];
          matched.push(cand);
          totalWk += cand.wk;
          totalPo += cand.po;
          break;
        }
      }
    }
    return { wk: totalWk, po: totalPo };
  }

  function evaluateTradeStatic(reqBody, rosData) {
    const rosters = (rosData && rosData.team_rosters) || {};
    const slots = (rosData && Array.isArray(rosData.roster_positions) && rosData.roster_positions.length)
      ? rosData.roster_positions
      : ["PG", "SG", "G", "SF", "PF", "F", "C", "UTIL", "UTIL"];
    const repObj = (rosData && rosData.replacement_ev) || {};
    const useHlth = Boolean(reqBody && reqBody.use_healthy_only);
    const repWk = Number(useHlth ? (repObj.healthy_weekly ?? repObj.weekly ?? 20.0) : (repObj.weekly ?? 20.0));
    const repPo = Number(useHlth ? (repObj.healthy_playoff ?? repObj.playoff ?? repWk) : (repObj.playoff ?? repWk));
    const ov = (reqBody && reqBody.health_overrides) || {};

    const teamAName = String(reqBody.user || state.user || "");
    const teamBName = String(reqBody.partner || state.tradePartner || "");
    const listA = rosters[teamAName] || [];
    const listB = rosters[teamBName] || [];
    const byId = new Map();
    [...listA, ...listB].forEach((p) => byId.set(String(p.player_id), p));

    const playerVals = (p) => {
      const pid = String(p.player_id);
      const pos = Array.isArray(p.fantasy_positions) && p.fantasy_positions.length
        ? p.fantasy_positions
        : String(p.positions || "UTIL").split("/").filter(Boolean);
      if (useHlth) {
        return { wk: Number(p.healthy_weekly_ev ?? p.weekly_lockin_ev ?? 15.0), po: Number(p.playoff_healthy_ev ?? p.playoff_weekly_ev ?? 15.0), positions: pos };
      }
      const baseWk = Number(p.weekly_lockin_ev ?? 15.0);
      const basePo = Number(p.playoff_weekly_ev ?? 15.0);
      const hlthWk = Number(p.healthy_weekly_ev ?? baseWk);
      const hlthPo = Number(p.playoff_healthy_ev ?? basePo);
      const defProb = Number(p.default_health_pct ?? 100) / 100;
      if (Object.prototype.hasOwnProperty.call(ov, pid)) {
        const tgtProb = Math.max(0, Math.min(1, Number(ov[pid])));
        if (Math.abs(tgtProb - defProb) >= 0.005) {
          if (defProb > 0.01) {
            const scale = tgtProb / defProb;
            return {
              wk: Math.max(0, Math.min(hlthWk, baseWk * scale)),
              po: Math.max(0, Math.min(hlthPo, basePo * scale)),
              positions: pos,
            };
          }
          return { wk: hlthWk * tgtProb, po: hlthPo * tgtProb, positions: pos };
        }
      }
      return { wk: baseWk, po: basePo, positions: pos };
    };

    const teamLineupVal = (pids, extraSpots = 0) => {
      const cands = [];
      pids.forEach((pid) => {
        const p = byId.get(String(pid));
        if (p) cands.push(playerVals(p));
      });
      for (let k = 0; k < Math.max(0, extraSpots); k++) {
        cands.push({ wk: repWk, po: repPo, positions: ["PG", "SG", "SF", "PF", "C"] });
      }
      return _maxWeightBipartiteMatch(slots, cands);
    };

    const giveA = new Set((reqBody.give_a_ids || []).map(String));
    const giveB = new Set((reqBody.give_b_ids || []).map(String));
    const aPids = listA.map((p) => String(p.player_id));
    const bPids = listB.map((p) => String(p.player_id));

    const aBefore = teamLineupVal(aPids);
    const bBefore = teamLineupVal(bPids);
    const aAfterPids = aPids.filter((id) => !giveA.has(id)).concat([...giveB]);
    const bAfterPids = bPids.filter((id) => !giveB.has(id)).concat([...giveA]);
    const aAfter = teamLineupVal(aAfterPids, Math.max(0, giveA.size - giveB.size));
    const bAfter = teamLineupVal(bAfterPids, Math.max(0, giveB.size - giveA.size));

    return {
      team_a: teamAName,
      team_b: teamBName,
      mode: useHlth ? "Healthy Only (No Injury)" : "Injury-Adjusted ROS",
      a_before_weekly_ev: aBefore.wk,
      a_after_weekly_ev: aAfter.wk,
      a_delta_weekly_ev: aAfter.wk - aBefore.wk,
      a_delta_playoff_ev: aAfter.po - aBefore.po,
      b_before_weekly_ev: bBefore.wk,
      b_after_weekly_ev: bAfter.wk,
      b_delta_weekly_ev: bAfter.wk - bBefore.wk,
      b_delta_playoff_ev: bAfter.po - bBefore.po,
      replacement_weekly_ev: repWk,
    };
  }

  function _makeTimeoutSignal(ms) {
    if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
      return { signal: AbortSignal.timeout(ms), cleanup: () => {} };
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => {
      const err = new Error("Request timed out");
      err.name = "TimeoutError";
      ctrl.abort(err);
    }, ms);
    return { signal: ctrl.signal, cleanup: () => clearTimeout(timer) };
  }

  function _computeTimeoutMs(_url, pKey, opts = {}) {
    if (opts.timeoutMs) return opts.timeoutMs;
    if (["matchup", "lock", "simulate", "league_matchups", "guide", "waivers"].includes(pKey)) {
      return Math.min(270000, Math.max(120000, Math.round(_simEstMs(pKey, state.simWorlds) * 4 + 45000)));
    }
    if (["backtest", "refresh", "rankings", "history", "trade", "draft"].includes(pKey)) {
      return 180000;
    }
    return 90000;
  }

  async function _waitForVisibleAndDelay(delayMs) {
    if (typeof document !== "undefined" && document.visibilityState === "hidden") {
      await new Promise((resolve) => {
        const onVis = () => {
          if (document.visibilityState === "visible") {
            document.removeEventListener("visibilitychange", onVis);
            resolve();
          }
        };
        document.addEventListener("visibilitychange", onVis);
      });
    }
    if (delayMs > 0) {
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
  }

  function _isIdempotentEndpoint(method, url) {
    const m = String(method || "GET").toUpperCase();
    if (m === "GET") return true;
    if (m !== "POST") return false;
    try {
      const path = new URL(String(url || ""), window.location.origin).pathname;
      return path === "/api/matchup" || path === "/api/guide" || path === "/api/trade/evaluate";
    } catch (_) {
      const u = String(url || "");
      return u.includes("/api/matchup") || u.includes("/api/guide") || u.includes("/api/trade/evaluate");
    }
  }

  function _isTransientError(err, status = null) {
    if (status !== null && status !== undefined) {
      return status === 429 || status === 500 || status === 502 || status === 503 || status === 504;
    }
    if (!err) return false;
    if (err.httpStatus !== undefined && err.httpStatus !== null) {
      return _isTransientError(null, err.httpStatus);
    }
    const name = String(err.name || "");
    if (name === "TimeoutError" || name === "AbortError") return true;
    const raw = String(err.message || err);
    return err instanceof TypeError || /failed to fetch|networkerror|load failed/i.test(raw);
  }

  let _activeTabAbortCtrl = null;

  function _makeTabCancelledError() {
    const e = new Error("Tab switched");
    e.isTabCancelled = true;
    return e;
  }

  function _combineSignals(timeoutSignal, externalSignal) {
    if (!externalSignal) return { signal: timeoutSignal, cleanup: () => {} };
    if (typeof AbortSignal !== "undefined" && typeof AbortSignal.any === "function") {
      return { signal: AbortSignal.any([timeoutSignal, externalSignal]), cleanup: () => {} };
    }
    const ctrl = new AbortController();
    const onTimeout = () => ctrl.abort(timeoutSignal.reason);
    const onExternal = () => ctrl.abort(_makeTabCancelledError());
    if (timeoutSignal.aborted) ctrl.abort(timeoutSignal.reason);
    else if (externalSignal.aborted) ctrl.abort(_makeTabCancelledError());
    else {
      timeoutSignal.addEventListener("abort", onTimeout, { once: true });
      externalSignal.addEventListener("abort", onExternal, { once: true });
    }
    return {
      signal: ctrl.signal,
      cleanup: () => {
        timeoutSignal.removeEventListener("abort", onTimeout);
        externalSignal.removeEventListener("abort", onExternal);
      },
    };
  }

  async function _fetchJsonWithRetry(method, url, body, opts = {}) {
    const externalSignal = opts.signal || null;
    if (externalSignal && externalSignal.aborted) {
      throw _makeTabCancelledError();
    }
    const pKey = opts.progressKey ?? _profileKeyFromUrl(url);
    const timeoutMs = _computeTimeoutMs(url, pKey, opts);
    const maxRetries = (opts.noRetry || IS_STATIC || !_isIdempotentEndpoint(method, url))
      ? 0
      : (opts.maxRetries ?? 2);
    const startedAt = performance.now();
    const totalBudgetMs = Math.min(285000, timeoutMs + 60000);
    const deadline = startedAt + totalBudgetMs;
    const silent = Boolean(opts.silent);
    const pTok = silent ? 0 : startActionProgress(pKey);
    const targetUrl = IS_STATIC ? (resolveStaticDataUrl(url) || url) : url;
    let hadErr = false;
    let cancelled = false;
    let lastErr = null;
    try {
      if (IS_STATIC && method !== "GET" && !resolveStaticDataUrl(url)) {
        throw new Error("This action requires the live local server (`sleeper-lockin serve`).");
      }
      let authRetried = false;
      for (let attempt = 0; attempt <= maxRetries; attempt++) {
        if (externalSignal && externalSignal.aborted) {
          cancelled = true;
          throw _makeTabCancelledError();
        }
        const remaining = deadline - performance.now();
        if (attempt > 0 && remaining < 4000) break;
        const attemptTimeoutMs = attempt === 0
          ? timeoutMs
          : Math.max(4000, Math.min(timeoutMs, Math.floor(remaining)));
        const { signal: timeoutSig, cleanup: cleanupTimeout } = _makeTimeoutSignal(attemptTimeoutMs);
        const { signal, cleanup: cleanupCombo } = _combineSignals(timeoutSig, externalSignal);
        try {
          let authHeaders = IS_STATIC ? {} : await _getAuthHeaders(false);
          if (externalSignal && externalSignal.aborted) {
            cancelled = true;
            throw _makeTabCancelledError();
          }
          const buildOpts = (hdrs) => {
            const o = { headers: { ...hdrs }, signal };
            if (method !== "GET") {
              o.method = method;
              o.headers["Content-Type"] = "application/json";
              o.body = JSON.stringify(body || {});
            }
            return o;
          };
          let res = await fetch(targetUrl, buildOpts(authHeaders));
          if (
            !IS_STATIC &&
            res.status === 401 &&
            !authRetried &&
            window.LockInAuth &&
            typeof window.LockInAuth.isSignedIn === "function" &&
            window.LockInAuth.isSignedIn()
          ) {
            authRetried = true;
            const freshHeaders = await _getAuthHeaders(true);
            if (freshHeaders && freshHeaders.Authorization) {
              authHeaders = freshHeaders;
              res = await fetch(targetUrl, buildOpts(authHeaders));
            }
          }
          if (!res.ok) {
            const errMsg = await _parseFetchError(res, { method, url: targetUrl });
            const httpErr = new Error(errMsg);
            httpErr.httpStatus = res.status;
            throw httpErr;
          }
          const data = await res.json();
          if (!IS_STATIC) _recordLatency(pKey, performance.now() - startedAt);
          clearErrorBanner();
          return data;
        } catch (err) {
          if ((externalSignal && externalSignal.aborted) || (err && (err.isTabCancelled || (err.cause && err.cause.isTabCancelled)))) {
            cancelled = true;
            throw _makeTabCancelledError();
          }
          lastErr = err;
          const canRetry = attempt < maxRetries && _isTransientError(err, err && err.httpStatus);
          if (!canRetry) break;
          const isHidden = typeof document !== "undefined" && document.visibilityState === "hidden";
          if (!silent && pTok) {
            if (isHidden) {
              setActionProgressStage(pTok, "Paused while tab is in background — will resume automatically...");
            } else if (err && (err.httpStatus === 429 || err.httpStatus >= 500)) {
              setActionProgressStage(pTok, "Server warming up — retrying automatically...");
            } else if (err && (err.name === "TimeoutError" || err.name === "AbortError")) {
              setActionProgressStage(pTok, "Checking server cache for completed result...");
            } else {
              setActionProgressStage(pTok, "Reconnecting & checking server cache...");
            }
          }
          const backoffMs = attempt === 0 ? 1500 : 3500;
          await _waitForVisibleAndDelay(backoffMs);
          if (externalSignal && externalSignal.aborted) {
            cancelled = true;
            throw _makeTabCancelledError();
          }
          if (performance.now() >= deadline - 4000) break;
          if (!silent && pTok) setActionProgressStage(pTok, "Retrying request (cached results return instantly)...");
        } finally {
          cleanupCombo();
          cleanupTimeout();
        }
      }
      hadErr = true;
      throw new Error(friendlyErrorMessage(lastErr), { cause: lastErr });
    } catch (err) {
      if (cancelled || (externalSignal && externalSignal.aborted) || (err && (err.isTabCancelled || (err.cause && err.cause.isTabCancelled)))) {
        cancelled = true;
        throw _makeTabCancelledError();
      }
      hadErr = true;
      if (err && err.cause) throw err;
      throw new Error(friendlyErrorMessage(err), { cause: err });
    } finally {
      if (!silent && pTok) {
        if (cancelled) {
          if (_progressActiveId === pTok) {
            if (_progressTimer) { clearInterval(_progressTimer); _progressTimer = null; }
            _progressOverrideStage = null;
            const bar = document.getElementById("global-progress-bar");
            if (bar) bar.classList.add("hidden");
          }
        } else {
          finishActionProgress(pTok, hadErr);
        }
      }
    }
  }

  async function apiGet(url, opts = {}) {
    return _fetchJsonWithRetry("GET", url, null, opts);
  }

  async function apiPost(url, body, opts = {}) {
    if (IS_STATIC && String(url || "").includes("/api/trade/evaluate")) {
      const rosKey = `ros:${state.leagueId}:${state.week}:${state.user}`;
      let rosData = state.cache[rosKey];
      if (!rosData) {
        rosData = await apiGet("/api/ros");
        state.cache[rosKey] = rosData;
      }
      clearErrorBanner();
      return evaluateTradeStatic(body || {}, rosData);
    }
    return _fetchJsonWithRetry("POST", url, body, opts);
  }

  const METHODOLOGIES = {
    gameday: [
      ["NYT-Style Win Odds & Range", "40,000 correlated Monte Carlo matchup draws simulate your roster vs opponent using shared NBA game shock (rho=0.20) plus asymmetric Skew-Normal outcomes. Likely Range = Win% under a +/-0.35 * margin SD regime shift."],
      ["Two-Sided Persistent Lock Memory", "Because Sleeper's API has no explicit is_locked flag on current-game scores, locks toggled for Your Team or Opponent persist on disk (data/lock_states.json) by league/season/week/roster and feed into Game-Day, Weekly Guide & Waivers. Expired 0-pt prior games are automatically marked UPCOMING."],
      ["Two-Stage v6 Projection Model", "Stage 1 predicts minutes from rolling role, starter status, B2B/rest & Vegas blowout spread; Stage 2 multiplies predicted minutes by smoothed efficiency + opponent Defense-vs-Position (DvP) + Vegas implied points."],
      ["Skew Dynamic Programming & Lineups", "EV Cutoff uses backward induction V[i] = E[max(Game_i, V[i+1])] using conformal 16th/84th percentile tails; Win% Cutoff optimizes H2H win probability. Starters use Hungarian bipartite assignment."],
      ["Holistic Multi-Player Lock Optimization", "Jointly evaluates all feasible collision-free subsets of open players x starting slots across 40,000 correlated simulations vs your opponent, preventing two players from both claiming the same slot (e.g. C) and contrasting Max Win%, Next Best count, Max Floor (Safest), Max EV, and High Ceiling approaches."],
      ["What-If Lock Simulation (No-Save Sandbox)", "Switch to Simulate mode (or click Simulate on any plan/call card) to test locking/unlocking players, pinning slots, or picking earlier-game FPTS against the saved baseline without modifying data/lock_states.json. Save Simulated Locks commits all staged changes atomically via /api/locks/batch."],
    ],
    matchups: [
      ["All-League Game-Correlated Simulation", "Evaluates every roster in the league simultaneously using a shared NBA game-environment shock matrix and your saved locks/slots, guaranteeing accurate pairwise H2H odds and All-Play percentages."],
      ["Multi-Team Compare & Group #1 Odds", "Selecting 2 teams renders the NYT-style Win Odds Gauge & Uncertainty Range; selecting 3+ teams computes each team's probability of finishing #1 among all compared rosters alongside overlapping distributions."],
      ["Per-Game EV, Range & Cutoffs", "Each player's remaining schedule shows per-game projected FPTS (v6), 68% conformal prediction range (16th–84th), and exact Skew DP Lock Cutoff for every remaining game this week."],
    ],
    recap: [
      ["Dynamic League Scoring", "Every NBA single-game boxscore, weekly peak, and season high is computed directly from your league's Sleeper scoring settings (pts, reb, ast, stl, blk, tpm, to, dd, td, bonuses) and uses official Sleeper per-game FPTS on the live week."],
      ["Confirmed Lock vs Live Starter", "On past finalized weeks every started score is a confirmed lock (PERFECT if within 0.5 pts of the player's weekly peak). On the live week, scores are marked LOCKED once saved or locked on an earlier game, and OPEN while still eligible to pass."],
      ["Causal Prior-Season Baseline", "Most Improved and Biggest Bust compare each player against their strictly earlier-season scoring average before the target week's Monday tipoff (min 4 prior games for Most Improved)."],
      ["Dual Lock-In Oracles", "Starter Oracle sums each started player's peak game (measuring Lock-In timing error / Pts Left); Full-Roster Oracle solves the slot-constrained optimum across starters + bench via Hungarian assignment."],
    ],
    guide: [
      ["Gameplan Posture Heuristic", "Classifies your matchup as Protect the Floor (>=62% win odds -> lock safe solid scores) vs Hunt Ceiling (<42% -> pass mid-tier scores for upside) vs Balanced DP (42%–62%)."],
      ["Positional Strength vs League Avg", "Maps each player's weekly EV to primary position buckets (Guards, Forwards, Centers, Bench Depth) and compares your team sum against the league mean."],
      ["Daily Leverage & DP Targets", "Combines number of your active starters vs opponent starters with Vegas O/U, DvP boost, and remaining DP cutoffs for every NBA game day."],
    ],
    waivers: [
      ["Dual-Lens Valuation (Short-Term vs ROS)", "Toggle between ⚡ Short-Term streaming (Win% + / EV + this week), 📈 ROS & Breakouts (rest-of-season EV, Playoff EV, durability, breakout upside & IR stashes), and 🔀 Blended."],
      ["Bipartite Swap Valuation", "Every free agent is paired against your weakest legally replaceable rostered slot via Hungarian assignment rather than comparing raw FPTS in a vacuum."],
      ["4 Empirical Role-Stickiness Factors", "Validated across 497 NBA injury-return events (48.1% avg retention): (1) Age ≤22 runway & FPM efficiency, (2) Lineup compatibility vs pure-C/PG backup or positional squeeze, (3) 2nd long-term injury keeping minutes open, and (4) Tanking/rebuilding team vs contender squeeze."],
      ["IR Stashes & Health Weighting", "Out/IR free agents with proven talent appear in ROS & Blended lenses discounted by player-specific v6.2 health%, age, durability, and soft-tissue body-part risk."],
    ],
    trade: [
      ["Injury-Adjusted vs Healthy Talent", "ROS values each player across the remaining regular season + Playoff Wks 22–24 using player-specific v6.2 health%, durability, age, height, and soft-tissue injury risk (customizable with sliders)."],
      ["Vacuum Decay & Role Stickiness", "Beyond 14 days, short-term injury vacuum decays toward long-term IR share while fill-in players adjust by their empirical role-stickiness multiplier (separating Sticky Breakouts from Short-Term Rentals)."],
      ["Replacement-Level Fairness", "When evaluating uneven N-for-M trades, empty roster spots created by sending away extra players are backfilled at league Waiver Replacement EV."],
    ],
    rankings: [
      ["10,000-Season Correlated Simulator", "Samples weekly team totals around each roster's regular-season and playoff EV using team weekly variance across remaining Sleeper schedule pairings."],
      ["Bracket Simulation", "Simulates full regular-season final standings, Top-2 First-Round Byes, 6-team single-elimination Playoff bracket, and Championship odds."],
    ],
    history: [
      ["Round-Robin All-Play & Schedule Luck", "Every manager is paired against every other manager each scoring week. Expected Wins = sum(All-Play Win% per week); Luck = Actual H2H Wins minus Expected Wins."],
      ["Starter Timing vs Full-Roster Slot Max", "Starter Oracle picks each started player's peak NBA game that week (isolating Lock-In timing -> Timing Left). Full-Roster Max evaluates ALL starters + bench enforcing positional slots via optimize_lineup (Bench Left)."],
      ["Passive Baseline & Skill Grade", "Passive = last NBA game of each starter's week. Skill% measures how much of the (Starter Oracle - Passive) upside gap you captured relative to league peers."],
    ],
    draft: [
      ["3-Lens Draft Evaluation", "Combined WAR backfills missed weeks with Waiver Replacement R (~Top-15 FA average) so injured stars aren't scored as 0-pt busts; Healthy Talent scores active weeks only; Raw tracks unadjusted total."],
      ["Isotonic Pick Curve", "Monotonically decreasing Isotonic Regression fits expected value at every Draft Pick # against league outcomes; Surplus = Actual minus Expected Curve."],
      ["ADP vs Pick Deltas", "vs ADP = Preseason ADP minus Actual Rank (+ = outperforming draft position); Rd.Pk preserves exact Round.Pick order (e.g. 1.9)."],
    ],
    backtest: [
      ["Chronological Walk-Forward Audit", "Models train strictly on past game weeks before predicting out-of-sample future weeks (zero future leakage)."],
      ["Conformal Coverage & Policy Edge", "Splits residual errors asymmetrically by scoring tier into 16th/84th quantiles targeting ~68% empirical coverage, and compares Skew DP Lock-In EV vs Passive & Naive heuristics."],
    ],
  };

  function renderMethodologyHtml(tabKey) {
    const cards = METHODOLOGIES[tabKey];
    if (!cards || !cards.length) return "";
    return `
      <details class="method-drawer">
        <summary>📐 Methodology, Formulas &amp; Audit Notes</summary>
        <div class="method-body">
          <div class="method-grid">
            ${cards.map(([h, p]) => `<div class="method-card"><h4>${escapeHtml(h)}</h4><p>${escapeHtml(p)}</p></div>`).join("")}
          </div>
        </div>
      </details>`;
  }

  function qs(params) {
    const usp = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== null && v !== undefined && v !== "") usp.set(k, String(v));
    });
    return usp.toString();
  }

  function setSkeleton(viewId) {
    const el = document.getElementById(`view-${viewId}`);
    if (el) {
      el.innerHTML = `<div class="skeleton-block"></div><div class="skeleton-block" style="height:280px;"></div>`;
    }
  }

  function updateTopbarFromMatchup(matchupData) {
    const pill = document.getElementById("top-win-pill");
    if (!pill || !matchupData) return;
    if (matchupData.win_prob === null || matchupData.win_prob === undefined) {
      pill.textContent = "BYE WEEK";
      pill.className = "win-pill";
      pill.removeAttribute("title");
      return;
    }
    const wp = matchupData.win_prob * 100;
    const simDelta = matchupData.simulation_delta;
    if (matchupData.is_simulated && simDelta && simDelta.has_changes) {
      const dTxt = simDelta.win_prob_delta_pct != null
        ? ` (${simDelta.win_prob_delta_pct >= 0 ? "+" : ""}${Number(simDelta.win_prob_delta_pct).toFixed(1)}%)`
        : "";
      pill.textContent = `🧪 SIM WIN ${wp.toFixed(1)}%${dTxt}`;
      pill.className = "win-pill sim";
      pill.title = `Simulated (not saved) · Base: ${simDelta.win_prob_before != null ? `${(simDelta.win_prob_before * 100).toFixed(1)}%` : "—"}`;
      return;
    }
    pill.textContent = `WIN ${wp.toFixed(1)}%`;
    pill.className = `win-pill${wp >= 58 ? "" : (wp >= 42 ? " mid" : " low")}`;
    if (matchupData.win_prob_low != null && matchupData.win_prob_high != null) {
      pill.title = `Range: ${Math.round(matchupData.win_prob_low * 100)}% – ${Math.round(matchupData.win_prob_high * 100)}%`;
    }
  }

  const SHORT_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

  function formatShortDateRange(startIso, endIso) {
    if (!startIso || !endIso) return "";
    const p1 = String(startIso).split("-");
    const p2 = String(endIso).split("-");
    if (p1.length !== 3 || p2.length !== 3) return `${startIso}–${endIso}`;
    const m1 = SHORT_MONTHS[Number(p1[1]) - 1];
    const d1 = Number(p1[2]);
    const m2 = SHORT_MONTHS[Number(p2[1]) - 1];
    const d2 = Number(p2[2]);
    if (!m1 || !m2 || !d1 || !d2) return `${startIso}–${endIso}`;
    return m1 === m2 ? `${m1} ${d1}–${d2}` : `${m1} ${d1}–${m2} ${d2}`;
  }

  function renderScoutBanner() {
    const el = document.getElementById("scout-mode-banner");
    if (!el) return;
    if (!state.homeUser || !state.user || state.user === state.homeUser) {
      el.classList.add("hidden");
      el.innerHTML = "";
      return;
    }
    const isAuthed = !IS_STATIC && window.LockInAuth && window.LockInAuth.isSignedIn();
    el.innerHTML = `
      <span>👀 Scouting <b>${escapeHtml(state.user)}</b> (your team: <b>${escapeHtml(state.homeUser)}</b>)</span>
      <div class="scout-banner-actions">
        <button type="button" class="btn btn-xs btn-primary" id="scout-back-btn">Back to ${escapeHtml(state.homeUser)}</button>
        ${isAuthed ? `<button type="button" class="btn btn-xs btn-ghost" id="scout-set-home-btn">Set as My Team</button>` : ""}
      </div>`;
    el.classList.remove("hidden");
    const backBtn = document.getElementById("scout-back-btn");
    if (backBtn) {
      backBtn.addEventListener("click", () => {
        const sel = document.getElementById("user-select");
        if (sel) sel.value = state.homeUser;
        state.user = state.homeUser;
        state.tradeGiveA.clear();
        state.tradeGiveB.clear();
        resetSimulationState();
        invalidateLockDependentCaches();
        initBootstrap()
          .then(() => loadTab(state.activeTab, true))
          .catch((err) => {
            showErrorBanner(err.message, () => initBootstrap().then(() => loadTab(state.activeTab, true)));
            showToast(err.message, true);
          });
      });
    }
    const setHomeBtn = document.getElementById("scout-set-home-btn");
    if (setHomeBtn) {
      setHomeBtn.addEventListener("click", async () => {
        state.homeUser = state.user;
        renderScoutBanner();
        if (window.LockInAuth && window.LockInAuth.isSignedIn()) {
          await window.LockInAuth.saveUserPrefs({
            leagueId: state.leagueId || "",
            username: state.user || "",
            sleeperUsername: state.sleeperUsername || "",
            simWorlds: state.simWorlds,
          });
        }
        showToast(`${state.user} is now saved as your team.`);
      });
    }
  }

  function renderDemoBanner() {
    const el = document.getElementById("demo-league-banner");
    if (!el) return;
    const lid = String(state.leagueId || (state.bootstrap && state.bootstrap.league_id) || "");
    const authedWithPrefs = Boolean(window.LockInAuth && window.LockInAuth.isSignedIn() && state.hasSavedPrefs);
    let dismissed = false;
    try { dismissed = Boolean(sessionStorage.getItem("demo_banner_dismissed")); } catch (_) {}
    if (IS_STATIC || lid !== "1411447269626003456" || authedWithPrefs || dismissed) {
      el.classList.add("hidden");
      el.innerHTML = "";
      return;
    }
    const lgName = (state.bootstrap && state.bootstrap.league_name) || "FBB League";
    el.innerHTML = `
      <span>Viewing Demo League (<b>${escapeHtml(lgName)}</b>) · Explore live analytics or load your own Sleeper roster</span>
      <div class="demo-banner-actions">
        <button type="button" class="btn btn-xs btn-primary" id="demo-load-team-btn">Load My Sleeper Team →</button>
        <button type="button" class="icon-btn demo-dismiss-btn" id="demo-dismiss-btn" aria-label="Dismiss demo banner"><svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M18 6L6 18M6 6l12 12"/></svg></button>
      </div>`;
    el.classList.remove("hidden");
    const loadBtn = document.getElementById("demo-load-team-btn");
    if (loadBtn) loadBtn.addEventListener("click", () => {
      const fn = document.getElementById("onboarding-dialog");
      if (fn && typeof fn.showModal === "function") {
        fn.showModal();
      } else {
        const sBtn = document.getElementById("settings-btn");
        if (sBtn) sBtn.click();
      }
    });
    const disBtn = document.getElementById("demo-dismiss-btn");
    if (disBtn) disBtn.addEventListener("click", () => {
      try { sessionStorage.setItem("demo_banner_dismissed", "1"); } catch (_) {}
      el.classList.add("hidden");
      el.innerHTML = "";
    });
  }

  function syncWeekSelectLabels(weeksList, currentWeek) {
    const weekSel = document.getElementById("week-select");
    if (!weekSel || !Array.isArray(weeksList)) return;
    const compact = window.innerWidth <= 600;
    const fmtMd = (s) => {
      const m = String(s || "").match(/^(\d{4})-(\d{2})-(\d{2})/);
      return m ? `${Number(m[2])}/${Number(m[3])}` : "";
    };
    const prevVal = currentWeek != null ? String(currentWeek) : weekSel.value;
    weekSel.innerHTML = "";
    weeksList.forEach((w) => {
      const wn = Number(w.week);
      const o = document.createElement("option");
      o.value = String(wn);
      const rStart = fmtMd(w.start);
      const rEnd = fmtMd(w.end);
      const range = (rStart && rEnd) ? `${rStart}–${rEnd}` : formatShortDateRange(w.start, w.end);
      const tag = w.is_live ? " · Live" : (w.is_playoff ? " · PO" : "");
      o.textContent = compact ? `Wk ${wn}${tag}` : `Wk ${wn}${tag}${range ? ` (${range})` : ""}`;
      if (String(wn) === prevVal) o.selected = true;
      weekSel.appendChild(o);
    });
    if (prevVal) weekSel.value = prevVal;
  }

  function wireSubDeck(viewEl, tabAttr, panelPrefix, stateKey, onActivate = null) {
    if (!viewEl) return () => {};
    const btns = [...viewEl.querySelectorAll(`[${tabAttr}]`)];
    const dataProp = tabAttr
      .replace(/^data-/, "")
      .replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
    const activate = (targetVal, focusTab = false) => {
      state[stateKey] = targetVal;
      let activePanel = null;
      btns.forEach((b) => {
        const val = b.dataset[dataProp];
        const on = val === targetVal;
        b.setAttribute("aria-selected", on ? "true" : "false");
        b.tabIndex = on ? 0 : -1;
        if (on && focusTab) b.focus();
        const panel = document.getElementById(`${panelPrefix}${val}`);
        if (panel) {
          panel.hidden = !on;
          if (on) activePanel = panel;
        }
      });
      if (typeof onActivate === "function") onActivate(targetVal, activePanel);
      requestAnimationFrame(() => {
        window.dispatchEvent(new Event("resize"));
      });
    };
    btns.forEach((btn, idx) => {
      btn.addEventListener("click", () => activate(btn.dataset[dataProp]));
      btn.addEventListener("keydown", (e) => {
        let next = -1;
        if (e.key === "ArrowRight") next = (idx + 1) % btns.length;
        else if (e.key === "ArrowLeft") next = (idx - 1 + btns.length) % btns.length;
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = btns.length - 1;
        if (next >= 0) {
          e.preventDefault();
          activate(btns[next].dataset[dataProp], true);
        }
      });
    });
    return activate;
  }

  function applyBootstrapUI(boot) {
    state.bootstrap = boot;
    if (boot.sim_config) {
      state.simConfig = { ...state.simConfig, ...boot.sim_config, canonical_slot_sims: state.simWorlds };
    }
    state.leagueId = boot.league_id;
    state.user = boot.selected_user;
    if (!state.homeUser && boot.selected_user) state.homeUser = boot.selected_user;
    state.liveWeek = Number(boot.live_week || boot.week || 1);

    const weeksList = Array.isArray(boot.weeks) && boot.weeks.length
      ? boot.weeks
      : Array.from({ length: Math.max(24, Number(boot.playoff_week_start || 22) + 2, Number(boot.week || 1)) }, (_, i) => ({
          week: i + 1,
          start: null,
          end: null,
          is_live: (i + 1) === state.liveWeek,
          is_playoff: (i + 1) >= Number(boot.playoff_week_start || 22),
        }));
    state.maxWeek = weeksList.reduce((acc, item) => Math.max(acc, Number(item.week || 0)), 24);

    const dateRangeTxt = formatShortDateRange(boot.week_start, boot.week_end);
    const weekStatusTag = boot.week === state.liveWeek
      ? "Live"
      : (boot.week < state.liveWeek ? "Archive" : "Preview");

    document.getElementById("league-id-input").value = boot.league_id;
    document.getElementById("topbar-league-title").textContent =
      `${boot.league_name} — Week ${boot.week}${dateRangeTxt ? ` (${dateRangeTxt})` : ""}`;
    const oppTxt = boot.opponent
      ? `vs ${boot.opponent.display_name} (${boot.opponent.wins}-${boot.opponent.losses})`
      : "Bye Week";
    const mVer = (state.simConfig && state.simConfig.model_version) || "v6.2";
    document.getElementById("topbar-matchup-sub").textContent =
      `${boot.my_team.display_name} (${boot.my_team.wins}-${boot.my_team.losses}) ${oppTxt} • ${weekStatusTag} • ${mVer} Minutes × Efficiency + Skew DP`;

    document.getElementById("rail-meta-text").innerHTML =
      `<b>${escapeHtml(boot.league_name)}</b><br>Season ${escapeHtml(boot.season)} • Wk ${boot.week} (${weekStatusTag})${dateRangeTxt ? `<br>${escapeHtml(dateRangeTxt)}` : ""}<br>${boot.num_teams} Teams • PO Wk ${boot.playoff_week_start} (${boot.playoff_teams} teams)`;

    const sel = document.getElementById("user-select");
    sel.innerHTML = "";
    boot.teams.forEach((t) => {
      const o = document.createElement("option");
      o.value = t.display_name;
      o.textContent = `${t.display_name} (${t.wins}-${t.losses})`;
      if (t.display_name === boot.selected_user) o.selected = true;
      sel.appendChild(o);
    });

    state.weeksList = weeksList;
    const weekSel = document.getElementById("week-select");
    if (weekSel) {
      syncWeekSelectLabels(weeksList, boot.week);
    }
    const prevBtn = document.getElementById("week-prev-btn");
    const nextBtn = document.getElementById("week-next-btn");
    if (prevBtn) prevBtn.disabled = IS_STATIC || Number(boot.week) <= 1;
    if (nextBtn) nextBtn.disabled = IS_STATIC || Number(boot.week) >= state.maxWeek;
    if (IS_STATIC) {
      const staticTip = "Static snapshot — use League Matchups to inspect all teams or run locally (`sleeper-lockin serve`) for live switching";
      if (sel) { sel.disabled = true; sel.title = staticTip; }
      if (weekSel) { weekSel.disabled = true; weekSel.title = staticTip; }
      if (prevBtn) prevBtn.title = staticTip;
      if (nextBtn) nextBtn.title = staticTip;
    }
    renderScoutBanner();
    renderDemoBanner();
  }

  async function initBootstrap() {
    const q = qs({ league_id: state.leagueId, week: state.week || null, user: state.user });
    const boot = await apiGet(`/api/bootstrap${q ? `?${q}` : ""}`);
    applyBootstrapUI(boot);
  }

  const TAB_TO_HUB = {
    gameday: { hub: "gameday", sub: null },
    guide: { hub: "gameday", sub: "gameplan" },
    moves: { hub: "moves", sub: null },
    waivers: { hub: "moves", sub: "waivers" },
    trade: { hub: "moves", sub: "trade" },
    ros: { hub: "moves", sub: "ros" },
    league: { hub: "league", sub: null },
    matchups: { hub: "league", sub: "matchups" },
    recap: { hub: "league", sub: "recap" },
    rankings: { hub: "league", sub: "rankings" },
    insights: { hub: "insights", sub: null },
    history: { hub: "insights", sub: "history" },
    draft: { hub: "insights", sub: "draft" },
    backtest: { hub: "insights", sub: "backtest" },
  };

  function _resolveLeafTab(tabOrHub) {
    const info = TAB_TO_HUB[tabOrHub] || { hub: "gameday", sub: null };
    if (info.hub === "gameday") return info.sub === "gameplan" ? "guide" : "gameday";
    if (info.hub === "moves") {
      const s = info.sub || state.movesSub || "waivers";
      return s === "ros" ? "trade" : s;
    }
    if (info.hub === "league") return info.sub || state.leagueSub || "matchups";
    if (info.hub === "insights") return info.sub || state.insightsSub || "history";
    return "gameday";
  }

  function _syncHubSubbarUI(hub, activeSub) {
    const hubEl = document.getElementById(hub === "gameday" ? "view-gameday" : `hub-${hub}`);
    if (!hubEl || hub === "gameday") return;
    hubEl.querySelectorAll(".hub-subtab[data-hub]").forEach((btn) => {
      const on = btn.dataset.sub === activeSub;
      btn.setAttribute("aria-selected", on ? "true" : "false");
      btn.tabIndex = on ? 0 : -1;
    });
    const panelViewId = (hub === "moves" && activeSub === "ros") ? "view-trade" : `view-${activeSub}`;
    hubEl.querySelectorAll(".hub-panel").forEach((p) => {
      p.classList.toggle("active", p.id === panelViewId);
    });
  }

  function switchTab(tabId) {
    if (window.SmartTables && typeof window.SmartTables.hideTooltip === "function") {
      window.SmartTables.hideTooltip();
    }
    const mapping = TAB_TO_HUB[tabId] || { hub: "gameday", sub: null };
    const hub = mapping.hub;
    state.hub = hub;

    let leafTab = "gameday";
    if (hub === "gameday") {
      if (mapping.sub === "gameplan") {
        state.gdSubTab = "gameplan";
      }
      leafTab = "gameday";
    } else if (hub === "moves") {
      const nextSub = mapping.sub || state.movesSub || "waivers";
      state.movesSub = nextSub;
      if (nextSub === "ros") state.tradeSubTab = "board";
      else if (nextSub === "trade") state.tradeSubTab = "builder";
      leafTab = nextSub === "ros" ? "trade" : nextSub;
      _syncHubSubbarUI("moves", nextSub);
    } else if (hub === "league") {
      const nextSub = mapping.sub || state.leagueSub || "matchups";
      state.leagueSub = nextSub;
      leafTab = nextSub;
      _syncHubSubbarUI("league", nextSub);
    } else if (hub === "insights") {
      const nextSub = mapping.sub || state.insightsSub || "history";
      state.insightsSub = nextSub;
      leafTab = nextSub;
      _syncHubSubbarUI("insights", nextSub);
    }

    state.activeTab = mapping.sub === "gameplan" ? "guide" : leafTab;
    document.body.classList.toggle("tab-gameday", hub === "gameday");

    document.querySelectorAll(".nav-item[data-hub], .mobile-bottom-item[data-hub]").forEach((btn) => {
      const isAct = btn.dataset.hub === hub;
      btn.classList.toggle("active", isAct);
      if (isAct) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });

    const activeViewId = hub === "gameday" ? "view-gameday" : `hub-${hub}`;
    document.querySelectorAll(".tab-view").forEach((v) => {
      v.classList.toggle("active", v.id === activeViewId);
    });

    const rail = document.getElementById("nav-rail");
    const backdrop = document.getElementById("rail-backdrop");
    if (rail) rail.classList.remove("open");
    if (backdrop) backdrop.classList.remove("open");

    const pBar = document.getElementById("global-progress-bar");
    if (pBar && _progressActiveId && _progressTimer) {
      const isGlobal = GLOBAL_PROGRESS_PROFILES.has(_progressProfileKey);
      const visibleNow = isGlobal || !_progressTabId || state.activeTab === _progressTabId || leafTab === _progressTabId;
      pBar.classList.toggle("hidden", !visibleNow);
    }

    if (hub === "gameday" && mapping.sub === "gameplan") {
      // Ensure Game-Day shell exists so #view-guide is mounted before loading guide
      const cachedGd = state.cache[_savedGameDayKey()];
      if (cachedGd) {
        renderGameDay(cachedGd);
        return;
      }
      loadTab("gameday");
      return;
    }
    loadTab(leafTab);
  }

  async function loadTab(tabId, force = false) {
    const resolved = _resolveLeafTab(tabId);
    if (_activeTabAbortCtrl) {
      try { _activeTabAbortCtrl.abort(); } catch (_) {}
      _activeTabAbortCtrl = null;
    }
    const ctrl = new AbortController();
    _activeTabAbortCtrl = ctrl;
    const reqOpts = { signal: ctrl.signal };
    try {
      if (resolved === "gameday") await loadGameDay(force, reqOpts);
      else if (resolved === "matchups") await loadMatchups(force, reqOpts);
      else if (resolved === "recap") await loadRecap(force, reqOpts);
      else if (resolved === "guide") {
        if (!document.getElementById("view-guide")) {
          state.gdSubTab = "gameplan";
          await loadGameDay(force, reqOpts);
        } else {
          await loadGuide(force, reqOpts);
        }
      } else if (resolved === "waivers") await loadWaivers(force, reqOpts);
      else if (resolved === "trade") await loadTradeRos(force, reqOpts);
      else if (resolved === "rankings") await loadRankings(force, reqOpts);
      else if (resolved === "history") await loadHistory(force, reqOpts);
      else if (resolved === "draft") await loadDraft(force, reqOpts);
      else if (resolved === "backtest") await loadBacktest(force, reqOpts);
    } catch (err) {
      if (ctrl.signal.aborted || (err && (err.isTabCancelled || (err.cause && err.cause.isTabCancelled)))) {
        return;
      }
      const el = document.getElementById(`view-${resolved}`);
      if (el) {
        el.innerHTML = `<div class="glass-card"><div class="kpi-lbl kpi-neg">Load Error</div><div class="call-why">${escapeHtml(err.message)}</div></div>`;
      }
      if (state.activeTab === resolved || state.activeTab === tabId) {
        showToast(err.message, true);
      }
    } finally {
      if (_activeTabAbortCtrl === ctrl) {
        _activeTabAbortCtrl = null;
      }
    }
  }

  function invalidateLockDependentCaches() {
    Object.keys(state.cache).forEach((k) => {
      if (k.startsWith("gameday:") || k.startsWith("matchups:") || k.startsWith("recap:") || k.startsWith("guide:") || k.startsWith("waivers:")) {
        delete state.cache[k];
      }
    });
  }

  function mirrorLocksToStorage(data) {
    try {
      if (!data || !data.league_id) return;
      const base = `sleeper_lockin:${data.league_id}:${data.season}:${data.week}`;
      if (data.my_roster_id != null) {
        localStorage.setItem(`${base}:${data.my_roster_id}`, JSON.stringify(data.my_saved_locks || {}));
      }
      if (data.opp_roster_id != null) {
        localStorage.setItem(`${base}:${data.opp_roster_id}`, JSON.stringify(data.opp_saved_locks || {}));
      }
    } catch (_) {
      // ignore storage quota / privacy mode errors
    }
  }

  // ------------------------------------------------------------------ TAB 1: GAME-DAY CENTER
  function _savedGameDayKey() {
    return `gameday:${state.leagueId}:${state.week}:${state.user}`;
  }

  function _cleanSlot(val) {
    if (typeof val !== "string") return null;
    const s = val.trim().toUpperCase();
    return (!s || s === "AUTO") ? null : s;
  }

  function _cleanScore(val) {
    if (val === null || val === undefined || typeof val === "boolean" || val === "") return null;
    const n = Number(val);
    return Number.isFinite(n) ? Math.round(n * 100) / 100 : null;
  }

  function _cleanLabel(val) {
    if (typeof val !== "string") return null;
    const s = val.trim();
    return s || null;
  }

  function cloneLockBundle(src) {
    const b = src || {};
    return {
      myLocks: { ...(b.myLocks || {}) },
      oppLocks: { ...(b.oppLocks || {}) },
      mySlots: { ...(b.mySlots || {}) },
      oppSlots: { ...(b.oppSlots || {}) },
      myScores: { ...(b.myScores || {}) },
      oppScores: { ...(b.oppScores || {}) },
      myLabels: { ...(b.myLabels || {}) },
      oppLabels: { ...(b.oppLabels || {}) },
    };
  }

  function extractSavedLockBundle(data) {
    const d = data || {};
    return {
      myLocks: { ...(d.my_saved_locks || {}) },
      oppLocks: { ...(d.opp_saved_locks || {}) },
      mySlots: { ...(d.my_saved_slots || {}) },
      oppSlots: { ...(d.opp_saved_slots || {}) },
      myScores: { ...(d.my_saved_scores || {}) },
      oppScores: { ...(d.opp_saved_scores || {}) },
      myLabels: { ...(d.my_saved_game_labels || {}) },
      oppLabels: { ...(d.opp_saved_game_labels || {}) },
    };
  }

  function ensureSaveDraft() {
    if (!state.saveDraft) {
      state.saveDraft = cloneLockBundle(state.savedLockState);
    }
    return state.saveDraft;
  }

  function ensureSimDraft() {
    if (!state.simDraft) {
      state.simDraft = cloneLockBundle(state.simAppliedDraft || state.savedLockState);
    }
    return state.simDraft;
  }

  function _currentSimScope(data = null) {
    const d = data || state.cache[_savedGameDayKey()] || state.lastRenderedGameDayData;
    const boot = state.bootstrap || {};
    const leagueId = String((d && d.league_id) || boot.league_id || state.leagueId || "").trim();
    const season = String((d && d.season) || boot.season || "").trim();
    const week = Number((d && d.week) || boot.week || state.week || state.liveWeek || 0);
    const rawRosterId = (d && d.my_roster_id != null)
      ? d.my_roster_id
      : (state.myRosterId != null ? state.myRosterId : (boot.my_team && boot.my_team.roster_id));
    const rosterId = Number(rawRosterId);
    const rosterUser = String((d && d.my_team_name) || (boot.my_team && boot.my_team.display_name) || state.user || "").trim();
    if (!leagueId || !season || !Number.isInteger(week) || week < 1 || !Number.isInteger(rosterId) || rosterId < 1) {
      return null;
    }
    return { leagueId, season, week, rosterId, rosterUser };
  }

  function _simHistoryStorageKey(scope) {
    if (!scope) return "";
    return `sleeper_lockin:sim_history:${scope.leagueId}:${scope.season}:${scope.week}:${scope.rosterId}`;
  }

  function _serializeSimHistoryForStorage(entries) {
    return (Array.isArray(entries) ? entries : []).slice(-8).map((e) => ({
      id: String(e.id || ""),
      seq: Number(e.seq || 1),
      fingerprint: String(e.fingerprint || ""),
      color: String(e.color || SIM_COMPARE_COLORS[1]),
      name: String(e.name || "Scenario").slice(0, 120),
      customName: Boolean(e.customName),
      draft: cloneLockBundle(e.draft),
      summary: e.summary || {},
    }));
  }

  function _persistSimHistory(scopeOverride = null) {
    const scope = scopeOverride || state.simScenariosScope || _currentSimScope();
    if (!scope) return;
    const serialized = _serializeSimHistoryForStorage(state.simHistory);
    const isAuthed = !IS_STATIC && window.LockInAuth && window.LockInAuth.isSignedIn();
    if (isAuthed) {
      if (serialized.length === 0) {
        window.LockInAuth.clearSimScenarios(scope).catch((err) => console.warn("Could not clear synced scenarios:", err));
      } else {
        window.LockInAuth.saveSimScenarios(scope, serialized).catch((err) => console.warn("Could not sync scenarios:", err));
      }
      return;
    }
    const key = _simHistoryStorageKey(scope);
    try {
      if (serialized.length === 0) localStorage.removeItem(key);
      else localStorage.setItem(key, JSON.stringify(serialized));
    } catch (_) {
      // ignore storage errors
    }
  }

  async function _hydrateSimHistoryForScope(data) {
    const scope = _currentSimScope(data);
    if (!scope) return;
    state.simScenariosScope = scope;
    const scopeKey = _simHistoryStorageKey(scope);
    if (state.simHydratingKey === scopeKey) return;
    state.simHydratingKey = scopeKey;
    try {
      let loaded = [];
      const isAuthed = !IS_STATIC && window.LockInAuth && window.LockInAuth.isSignedIn();
      if (isAuthed) {
        loaded = await window.LockInAuth.loadSimScenarios(scope);
      } else {
        try {
          const raw = localStorage.getItem(scopeKey);
          if (raw) {
            const parsed = JSON.parse(raw);
            if (Array.isArray(parsed)) loaded = parsed;
          }
        } catch (_) {
          loaded = [];
        }
      }
      const curKey = _simHistoryStorageKey(state.simScenariosScope);
      if (curKey !== scopeKey || !Array.isArray(loaded) || loaded.length === 0) return;

      const existingFps = new Set(state.simHistory.map((e) => e.fingerprint));
      let maxSeq = state.simHistorySeq || 0;
      let added = 0;
      loaded.slice(-8).forEach((rawItem, idx) => {
        if (!rawItem || typeof rawItem !== "object" || !rawItem.draft || !rawItem.summary) return;
        const fp = String(rawItem.fingerprint || _lockBundleFingerprint(rawItem.draft));
        if (existingFps.has(fp)) return;
        existingFps.add(fp);
        const seq = Math.max(1, Number(rawItem.seq) || (idx + 1));
        if (seq > maxSeq) maxSeq = seq;
        const color = typeof rawItem.color === "string" && rawItem.color
          ? rawItem.color
          : SIM_COMPARE_COLORS[((seq - 1) % (SIM_COMPARE_COLORS.length - 1)) + 1];
        state.simHistory.push({
          id: typeof rawItem.id === "string" && rawItem.id ? rawItem.id : `sim_${seq}`,
          seq,
          fingerprint: fp,
          color,
          name: String(rawItem.name || `Sim #${seq}`).slice(0, 120),
          customName: Boolean(rawItem.customName),
          draft: cloneLockBundle(rawItem.draft),
          data: null,
          summary: rawItem.summary,
        });
        added += 1;
      });
      if (state.simHistory.length > 8) {
        state.simHistory = state.simHistory.slice(-8);
      }
      state.simHistorySeq = Math.max(state.simHistorySeq, maxSeq);
      if (added > 0) {
        if (state.activeTab === "gameday" && !state.simBusy) {
          const view = document.getElementById("view-gameday");
          const activeData = state.lastRenderedGameDayData || state.cache[_savedGameDayKey()];
          if (view && activeData) {
            const openStates = [...view.querySelectorAll("details")].map((d) => d.open);
            renderGameDay(activeData);
            _restoreDetailsState(view, openStates);
          }
        }
      }
    } catch (err) {
      console.warn("Could not load saved What-If scenarios:", err);
    } finally {
      if (state.simHydratingKey === scopeKey) {
        state.simHydratingKey = null;
      }
    }
  }

  function clearSimHistory() {
    state.simHistory = [];
    state.simHistorySeq = 0;
    state.simActiveId = null;
    state.simCompareOpen = false;
    state.simExpandedIds = {};
    state.simOverlayIds = {};
  }

  function resetSimulationState(keepHistory = false) {
    state.lockMode = "save";
    state.saveDraft = null;
    state.simDraft = null;
    state.simAppliedDraft = null;
    state.simMatchupData = null;
    state.simActiveId = null;
    if (!keepHistory) {
      clearSimHistory();
    }
  }

  function _lockBundleFingerprint(bundle) {
    const b = bundle || {};
    const normMap = (m) => {
      const obj = m || {};
      const out = {};
      Object.keys(obj).sort().forEach((k) => {
        if (obj[k] !== undefined) out[k] = obj[k];
      });
      return out;
    };
    return JSON.stringify({
      ml: normMap(b.myLocks),
      ol: normMap(b.oppLocks),
      ms: normMap(b.mySlots),
      os: normMap(b.oppSlots),
      msc: normMap(b.myScores),
      osc: normMap(b.oppScores),
      mlb: normMap(b.myLabels),
      olb: normMap(b.oppLabels),
    });
  }

  function _shortPlayerName(fullName) {
    const parts = String(fullName || "").trim().split(/\s+/);
    if (parts.length <= 1) return parts[0] || "Player";
    return parts[parts.length - 1];
  }

  function _buildAutoSimName(seq, simDelta) {
    const changes = (simDelta && Array.isArray(simDelta.changes)) ? simDelta.changes : [];
    const myCh = changes.filter((c) => c.side !== "opp");
    const oppCh = changes.filter((c) => c.side === "opp");
    const parts = [];
    if (myCh.length > 0) {
      const names = myCh.slice(0, 2).map((c) => _shortPlayerName(c.player_name));
      if (myCh.length > 2) names.push(`+${myCh.length - 2}`);
      const verb = myCh.every((c) => c.action === "unlock") ? "Unlock" : "Lock";
      parts.push(`${verb} ${myCh.length} (${names.join(", ")})`);
    }
    if (oppCh.length > 0) {
      const names = oppCh.slice(0, 2).map((c) => _shortPlayerName(c.player_name));
      if (oppCh.length > 2) names.push(`+${oppCh.length - 2}`);
      parts.push(`Opp: ${names.join(", ")}`);
    }
    return parts.length ? `Sim #${seq} · ${parts.join(" · ")}` : `Sim #${seq}`;
  }

  function recordSimHistoryEntry(draft, data) {
    const simDelta = data && data.simulation_delta;
    if (!data || !data.is_simulated || !simDelta || !simDelta.has_changes) return null;
    const fp = _lockBundleFingerprint(draft);
    const existing = state.simHistory.find((e) => e.fingerprint === fp);
    const summary = {
      winProb: data.win_prob,
      winProbLow: data.win_prob_low,
      winProbHigh: data.win_prob_high,
      winDeltaPct: simDelta.win_prob_delta_pct,
      myEv: Number(data.my && data.my.mean || 0),
      myP10: Number(data.my && data.my.p10 || 0),
      myP90: Number(data.my && data.my.p90 || 0),
      mySd: Number(data.my && data.my.sd || 0),
      oppEv: data.opp ? Number(data.opp.mean || 0) : null,
      margin: data.margin_mean != null ? Number(data.margin_mean) : null,
      marginSd: data.margin_sd != null ? Number(data.margin_sd) : null,
      changes: Array.isArray(simDelta.changes) ? simDelta.changes : [],
    };
    if (existing) {
      existing.draft = cloneLockBundle(draft);
      existing.data = data;
      existing.summary = summary;
      state.simActiveId = existing.id;
      _persistSimHistory(_currentSimScope(data));
      return existing;
    }
    const seq = ++state.simHistorySeq;
    const color = SIM_COMPARE_COLORS[((seq - 1) % (SIM_COMPARE_COLORS.length - 1)) + 1];
    const entry = {
      id: `sim_${seq}`,
      seq,
      fingerprint: fp,
      color,
      name: _buildAutoSimName(seq, simDelta),
      customName: false,
      draft: cloneLockBundle(draft),
      data,
      summary,
    };
    state.simHistory.push(entry);
    if (state.simHistory.length > 8) {
      const dropIdx = state.simHistory.findIndex((e) => e.id !== entry.id);
      if (dropIdx >= 0) {
        const dropped = state.simHistory.splice(dropIdx, 1)[0];
        delete state.simOverlayIds[dropped.id];
        delete state.simExpandedIds[dropped.id];
      }
    }
    state.simActiveId = entry.id;
    _persistSimHistory(_currentSimScope(data));
    return entry;
  }

  function viewSimHistoryEntry(simId) {
    if (state.simBusy) return;
    const view = document.getElementById("view-gameday");
    const openStates = view ? [...view.querySelectorAll("details")].map((d) => d.open) : [];
    if (simId === "baseline") {
      const baseData = state.cache[_savedGameDayKey()];
      if (!baseData) return;
      state.simActiveId = null;
      state.simMatchupData = null;
      state.simDraft = cloneLockBundle(state.savedLockState);
      state.simAppliedDraft = cloneLockBundle(state.savedLockState);
      renderGameDay(baseData);
      _restoreDetailsState(view, openStates);
      return;
    }
    const entry = state.simHistory.find((e) => e.id === simId);
    if (!entry) return;
    if (!entry.data) {
      runLockSimulation(cloneLockBundle(entry.draft), {
        successToast: `Loaded saved scenario: ${entry.name}`,
      });
      return;
    }
    state.lockMode = "simulate";
    state.simActiveId = entry.id;
    state.simDraft = cloneLockBundle(entry.draft);
    state.simAppliedDraft = cloneLockBundle(entry.draft);
    state.simMatchupData = entry.data;
    renderGameDay(entry.data);
    _restoreDetailsState(view, openStates);
  }

  function tweakSimHistoryEntry(simId) {
    if (state.simBusy) return;
    if (simId === "baseline") {
      state.lockMode = "simulate";
      viewSimHistoryEntry(simId);
      const tbl = document.getElementById("gd-matrix-table");
      if (tbl) tbl.scrollIntoView({ behavior: "smooth", block: "start" });
      showToast("Loaded Baseline — edit locks in the tables & click Run Simulation to branch.");
      return;
    }
    const entry = state.simHistory.find((e) => e.id === simId);
    if (!entry) return;
    if (!entry.data) {
      runLockSimulation(cloneLockBundle(entry.draft), {
        successToast: `Loaded ${entry.name} — edit locks in the tables & click Run Simulation to branch.`,
      }).then(() => {
        const tbl = document.getElementById("gd-matrix-table");
        if (tbl) tbl.scrollIntoView({ behavior: "smooth", block: "start" });
      });
      return;
    }
    viewSimHistoryEntry(simId);
    const tbl = document.getElementById("gd-matrix-table");
    if (tbl) tbl.scrollIntoView({ behavior: "smooth", block: "start" });
    showToast(`Loaded ${entry.name} — edit locks in the tables & click Run Simulation to branch.`);
  }

  function commitSimHistoryEntry(simId) {
    if (state.simBusy) return;
    const entry = state.simHistory.find((e) => e.id === simId);
    if (!entry) return;
    state.simDraft = cloneLockBundle(entry.draft);
    commitSimulatedLocks();
  }

  function renameSimHistoryEntry(simId) {
    const entry = state.simHistory.find((e) => e.id === simId);
    if (!entry) return;
    const entered = window.prompt("Rename simulation scenario:", entry.name);
    if (entered === null) return;
    const clean = entered.trim();
    if (!clean) return;
    entry.name = clean.slice(0, 120);
    entry.customName = true;
    _persistSimHistory();
    const view = document.getElementById("view-gameday");
    const openStates = view ? [...view.querySelectorAll("details")].map((d) => d.open) : [];
    const activeData = state.lastRenderedGameDayData || state.cache[_savedGameDayKey()];
    if (activeData) {
      renderGameDay(activeData);
      _restoreDetailsState(view, openStates);
    }
  }

  function deleteSimHistoryEntry(simId) {
    if (state.simBusy) return;
    const idx = state.simHistory.findIndex((e) => e.id === simId);
    if (idx < 0) return;
    state.simHistory.splice(idx, 1);
    delete state.simOverlayIds[simId];
    delete state.simExpandedIds[simId];
    _persistSimHistory();
    if (state.simActiveId === simId) {
      const next = state.simHistory[state.simHistory.length - 1];
      if (next && next.data) {
        viewSimHistoryEntry(next.id);
      } else {
        viewSimHistoryEntry("baseline");
      }
      return;
    }
    const view = document.getElementById("view-gameday");
    const openStates = view ? [...view.querySelectorAll("details")].map((d) => d.open) : [];
    const activeData = state.lastRenderedGameDayData || state.cache[_savedGameDayKey()];
    if (activeData) {
      renderGameDay(activeData);
      _restoreDetailsState(view, openStates);
    }
  }

  function buildOverlayScenariosList(activeData) {
    const out = [];
    const baseData = state.cache[_savedGameDayKey()];
    if (state.simOverlayIds.baseline && baseData && baseData.my && Array.isArray(baseData.my.draws)) {
      out.push({
        id: "baseline",
        label: "Baseline",
        color: SIM_COMPARE_COLORS[0],
        draws: baseData.my.draws,
        mean: Number(baseData.my.mean || 0),
        winProbTxt: baseData.win_prob != null ? `${(baseData.win_prob * 100).toFixed(1)}%` : "",
        isActive: state.simActiveId == null && !(activeData && activeData.is_simulated),
      });
    }
    state.simHistory.forEach((entry) => {
      if (!state.simOverlayIds[entry.id]) return;
      const d = entry.data;
      if (!d || !d.my || !Array.isArray(d.my.draws)) return;
      out.push({
        id: entry.id,
        label: entry.name,
        color: entry.color,
        draws: d.my.draws,
        mean: Number(d.my.mean || 0),
        winProbTxt: d.win_prob != null ? `${(d.win_prob * 100).toFixed(1)}%` : "",
        isActive: state.simActiveId === entry.id,
      });
    });
    return out;
  }

  function _renderGameDayCharts(data) {
    if (!data || !data.opp) return;
    const distEl = document.getElementById("gd-dist-chart");
    const trajEl = document.getElementById("gd-traj-chart");
    if (!distEl) return;
    Charts.plotMatchupDist("gd-dist-chart", data, buildOverlayScenariosList(data));
    if (data.win_trajectory && trajEl) {
      Charts.plotWinTrajectory("gd-traj-chart", data.win_trajectory);
      renderTrajectoryBreakdown("gd-traj-breakdown", data.win_trajectory);
    }
  }

  function refreshDistChartOverlay() {
    const activeData = state.lastRenderedGameDayData || state.cache[_savedGameDayKey()];
    if (!activeData || !activeData.opp) return;
    const maDlg = document.getElementById("matchup-analytics-dialog");
    if (maDlg && maDlg.open && document.getElementById("ma-dist-chart")) {
      Charts.plotMatchupDist("ma-dist-chart", activeData, buildOverlayScenariosList(activeData));
    }
    const overlayBtn = document.getElementById("sim-cmp-overlay-all-btn");
    if (overlayBtn) {
      const cnt = Object.values(state.simOverlayIds).filter(Boolean).length;
      overlayBtn.textContent = cnt > 0 ? `Clear Overlay (${cnt})` : "Overlay on Chart";
      overlayBtn.classList.toggle("btn-sim", cnt > 0);
    }
  }

  function toggleAllChartOverlays() {
    const anyChecked = Object.values(state.simOverlayIds).some(Boolean);
    if (anyChecked) {
      state.simOverlayIds = {};
    } else {
      state.simOverlayIds = { baseline: true };
      state.simHistory.filter((e) => Boolean(e.data)).slice(-4).forEach((e) => {
        state.simOverlayIds[e.id] = true;
      });
    }
    document.querySelectorAll(".sim-cmp-overlay-cb").forEach((cb) => {
      cb.checked = Boolean(state.simOverlayIds[cb.dataset.simId]);
    });
    const activeData = state.lastRenderedGameDayData || state.cache[_savedGameDayKey()];
    const maDlg = document.getElementById("matchup-analytics-dialog");
    if (!anyChecked && activeData && activeData.opp && !(maDlg && maDlg.open)) {
      _openMatchupAnalyticsSheet({ kind: "gameday", data: activeData });
    }
    refreshDistChartOverlay();
  }

  function _renderSimCompareTray() {
    if (!Array.isArray(state.simHistory) || state.simHistory.length === 0) return "";
    const baseData = state.cache[_savedGameDayKey()];
    const isAuthed = !IS_STATIC && window.LockInAuth && window.LockInAuth.isSignedIn();
    const rows = [];
    if (baseData && baseData.my) {
      rows.push({
        id: "baseline",
        isBaseline: true,
        isHydrated: true,
        color: SIM_COMPARE_COLORS[0],
        name: "Baseline (Saved)",
        isViewing: state.simActiveId == null,
        winProb: baseData.win_prob,
        winProbLow: baseData.win_prob_low,
        winProbHigh: baseData.win_prob_high,
        winDeltaPct: null,
        myEv: Number(baseData.my.mean || 0),
        myP10: Number(baseData.my.p10 || 0),
        myP90: Number(baseData.my.p90 || 0),
        mySd: Number(baseData.my.sd || 0),
        oppEv: baseData.opp ? Number(baseData.opp.mean || 0) : null,
        margin: baseData.margin_mean != null ? Number(baseData.margin_mean) : null,
        marginSd: baseData.margin_sd != null ? Number(baseData.margin_sd) : null,
        changes: [],
      });
    }
    state.simHistory.forEach((e) => {
      rows.push({
        id: e.id,
        isBaseline: false,
        isHydrated: Boolean(e.data),
        color: e.color,
        name: e.name,
        isViewing: state.simActiveId === e.id,
        ...e.summary,
      });
    });

    const maxWin = rows.length >= 2 ? Math.max(...rows.map((r) => (r.winProb != null ? Number(r.winProb) : -1))) : null;
    const maxEv = rows.length >= 2 ? Math.max(...rows.map((r) => Number(r.myEv || -1))) : null;
    const maxP10 = rows.length >= 2 ? Math.max(...rows.map((r) => Number(r.myP10 || -1))) : null;
    const overlayCount = Object.values(state.simOverlayIds).filter(Boolean).length;

    const bodyRowsHtml = rows.map((r) => {
      const expanded = Boolean(state.simExpandedIds[r.id]);
      const overlayChecked = Boolean(state.simOverlayIds[r.id]);
      const isBestWin = maxWin !== null && r.winProb != null && Math.abs(r.winProb - maxWin) < 1e-4;
      const isBestEv = maxEv !== null && Math.abs(r.myEv - maxEv) < 0.05;
      const isBestFloor = maxP10 !== null && Math.abs(r.myP10 - maxP10) < 0.05;
      const wpTxt = r.winProb != null ? `${(r.winProb * 100).toFixed(1)}%` : "—";
      const deltaTxt = r.winDeltaPct != null ? ` ${_deltaPillHtml(r.winDeltaPct, 1, "%")}` : "";
      const marginTxt = r.margin != null ? _fmtSigned(r.margin, 1) : "—";
      const oppTxt = r.oppEv != null ? `Opp ${r.oppEv.toFixed(1)}` : "";
      const viewLabel = r.isViewing ? "Viewing" : (r.isHydrated ? "View" : "Load & View");

      const rowHtml = `
        <tr class="sim-cmp-row${r.isViewing ? " is-viewing" : ""}${r.isBaseline ? " is-baseline" : ""}">
          <td class="sim-cmp-col-overlay" style="width:28px;text-align:center;">
            <input type="checkbox" class="sim-cmp-overlay-cb" data-sim-id="${escapeHtml(r.id)}" ${overlayChecked ? "checked" : ""} aria-label="Overlay ${escapeHtml(r.name)} on chart" title="${r.isHydrated ? `Overlay ${escapeHtml(r.name)} on distribution chart` : "Click Load & View first to compute curve"}" />
          </td>
          <td class="sim-cmp-col-name">
            <div class="sim-cmp-name-cell">
              <button type="button" class="sim-cmp-expand-btn" data-sim-id="${escapeHtml(r.id)}" aria-expanded="${expanded ? "true" : "false"}" title="${expanded ? "Collapse details" : "Expand lock details"}">${expanded ? "▾" : "▸"}</button>
              <span class="sim-cmp-dot" style="background:${r.color};"></span>
              <span class="sim-cmp-name">${escapeHtml(r.name)}</span>
              ${!r.isBaseline ? `<button type="button" class="sim-cmp-rename-btn" data-sim-id="${escapeHtml(r.id)}" title="Rename scenario">✎</button>` : ""}
              ${r.isViewing ? `<span class="badge badge-sim">Viewing</span>` : ""}
              ${r.isBaseline ? `<span class="badge badge-cyan">Saved</span>` : ""}
            </div>
          </td>
          <td class="num sim-cmp-col-win" data-label="Win%">
            <b>${wpTxt}</b>${deltaTxt}${isBestWin ? `<span class="sim-cmp-win-tag" title="Highest Win Probability">🏆 Best</span>` : ""}
          </td>
          <td class="num sim-cmp-col-ev" data-label="My EV">
            <b>${Number(r.myEv || 0).toFixed(1)}</b>${isBestEv ? `<span class="sim-cmp-win-tag" title="Highest Expected Points">EV+</span>` : ""}
            <span class="sim-cmp-sub">P10–90: ${Number(r.myP10 || 0).toFixed(0)}–${Number(r.myP90 || 0).toFixed(0)}${isBestFloor ? " ★" : ""}</span>
          </td>
          <td class="num sim-cmp-col-sd" data-label="SD">${Number(r.mySd || 0).toFixed(1)}</td>
          <td class="num sim-cmp-col-margin" data-label="Margin">
            <b>${marginTxt}</b>
            ${oppTxt ? `<span class="sim-cmp-sub">${oppTxt}</span>` : ""}
          </td>
          <td class="num sim-cmp-col-actions">
            <div class="sim-cmp-actions">
              <button type="button" class="btn btn-xs ${r.isViewing ? "btn-ghost" : ""} sim-cmp-view-btn" data-sim-id="${escapeHtml(r.id)}" ${r.isViewing ? "disabled" : ""}>${viewLabel}</button>
              <button type="button" class="btn btn-xs sim-cmp-tweak-btn" data-sim-id="${escapeHtml(r.id)}" title="Load into tables to modify & branch">Tweak</button>
              ${!r.isBaseline ? `<button type="button" class="btn btn-xs btn-emerald sim-cmp-save-btn" data-sim-id="${escapeHtml(r.id)}" title="Commit this scenario's locks">💾 Save</button>` : ""}
              ${!r.isBaseline ? `<button type="button" class="btn btn-xs btn-ghost sim-cmp-del-btn" data-sim-id="${escapeHtml(r.id)}" title="Remove from compare list">×</button>` : ""}
            </div>
          </td>
        </tr>`;

      if (!expanded) return rowHtml;

      const myCh = (r.changes || []).filter((c) => c.side !== "opp");
      const oppCh = (r.changes || []).filter((c) => c.side === "opp");
      const fmtCh = (c) => {
        if (c.action === "unlock") return `${c.player_name} (Unlock)`;
        const sl = c.display_slot ? ` → ${c.display_slot}` : "";
        const sc = c.display_score != null ? ` (${Number(c.display_score).toFixed(1)})` : "";
        return `${c.player_name}${sl}${sc}`;
      };
      const wpRange = (r.winProbLow != null && r.winProbHigh != null)
        ? `${Math.round(r.winProbLow * 100)}–${Math.round(r.winProbHigh * 100)}%`
        : "—";
      const detailHtml = r.isBaseline
        ? `<span class="sim-cmp-detail-lbl">Saved Baseline:</span> ${Object.values(state.savedLockState.myLocks || {}).filter(Boolean).length} your locks · ${Object.values(state.savedLockState.oppLocks || {}).filter(Boolean).length} opp locks · Win% Range: <b>${wpRange}</b>${r.marginSd != null ? ` · Margin SD ±${Number(r.marginSd).toFixed(1)}` : ""}`
        : `
          <div class="sim-cmp-detail-grid">
            <div><span class="sim-cmp-detail-lbl">My Changes:</span> ${myCh.length ? myCh.map((c) => `<span class="badge badge-sim">${escapeHtml(fmtCh(c))}</span>`).join(" ") : "<span class='muted'>None</span>"}</div>
            <div><span class="sim-cmp-detail-lbl">Opp Changes:</span> ${oppCh.length ? oppCh.map((c) => `<span class="badge badge-amber">${escapeHtml(fmtCh(c))}</span>`).join(" ") : "<span class='muted'>None</span>"}</div>
            <div><span class="sim-cmp-detail-lbl">Win% Range:</span> <b>${wpRange}</b>${r.marginSd != null ? ` · Margin SD ±${Number(r.marginSd).toFixed(1)}` : ""}</div>
          </div>`;

      return `${rowHtml}<tr class="sim-cmp-detail-row"><td colspan="7">${detailHtml}</td></tr>`;
    }).join("");

    return `
      <div class="sim-compare-card" id="sim-compare-card">
        <div class="sim-compare-head">
          <div class="sim-compare-head-left">
            <span class="sim-compare-title">📊 Compare Simulations</span>
            <span class="badge badge-sim">${state.simHistory.length} saved</span>
            ${isAuthed ? `<span class="badge sim-cmp-saved-badge" title="Saved privately to your Google account">☁️ Synced</span>` : ""}
            <span class="muted sim-compare-sub" style="font-size:11.5px;">View scenarios or check rows to overlay curves in Charts</span>
          </div>
          <div class="sim-compare-head-right">
            <button type="button" class="btn btn-xs${overlayCount > 0 ? " btn-sim" : ""}" id="sim-cmp-overlay-all-btn">${overlayCount > 0 ? `Clear Overlay (${overlayCount})` : "Overlay on Chart"}</button>
            <button type="button" class="btn btn-xs btn-ghost" id="sim-cmp-clear-btn">Clear History</button>
            <button type="button" class="btn btn-xs btn-ghost" id="sim-cmp-toggle-btn" aria-expanded="${state.simCompareOpen ? "true" : "false"}" aria-controls="sim-compare-body">${state.simCompareOpen ? "Collapse ▾" : "Expand ▸"}</button>
          </div>
        </div>
        <div id="sim-compare-body" class="sim-compare-body${state.simCompareOpen ? "" : " hidden"}">
          <div class="sim-compare-table-wrap" tabindex="0" role="region" aria-label="Simulation scenario comparison">
            <table class="sim-compare-table">
              <thead>
                <tr>
                  <th style="width:28px;text-align:center;" title="Check scenarios to overlay on the distribution chart">📈</th>
                  <th>Scenario</th>
                  <th class="num">Win% (Δ)</th>
                  <th class="num">My EV (P10–P90)</th>
                  <th class="num">SD</th>
                  <th class="num">Margin</th>
                  <th class="num">Actions</th>
                </tr>
              </thead>
              <tbody>${bodyRowsHtml}</tbody>
            </table>
          </div>
        </div>
      </div>`;
  }

  function _sideKeys(side) {
    return side === "opp"
      ? { locks: "oppLocks", slots: "oppSlots", scores: "oppScores", labels: "oppLabels" }
      : { locks: "myLocks", slots: "mySlots", scores: "myScores", labels: "myLabels" };
  }

  function applyLockUpdateToDraft(draft, side, playerId, checked, slotVal, explicitUnlock, scoreVal, gameLabelVal) {
    const keys = _sideKeys(side);
    const pid = String(playerId);
    const slotClean = _cleanSlot(slotVal);
    const scoreClean = checked ? _cleanScore(scoreVal) : null;
    const labelClean = (checked && scoreClean !== null) ? _cleanLabel(gameLabelVal) : null;

    if (checked) {
      draft[keys.locks][pid] = true;
      if (slotClean) draft[keys.slots][pid] = slotClean;
      else delete draft[keys.slots][pid];
      if (scoreClean !== null) {
        draft[keys.scores][pid] = scoreClean;
        if (labelClean) draft[keys.labels][pid] = labelClean;
        else delete draft[keys.labels][pid];
      } else {
        delete draft[keys.scores][pid];
        delete draft[keys.labels][pid];
      }
    } else if (explicitUnlock) {
      draft[keys.locks][pid] = false;
      delete draft[keys.slots][pid];
      delete draft[keys.scores][pid];
      delete draft[keys.labels][pid];
    } else {
      delete draft[keys.locks][pid];
      delete draft[keys.slots][pid];
      delete draft[keys.scores][pid];
      delete draft[keys.labels][pid];
    }
    return draft;
  }

  function _playerEntryDiffers(draft, saved, side, pid) {
    const keys = _sideKeys(side);
    const dLocks = draft[keys.locks] || {};
    const sLocks = saved[keys.locks] || {};
    const dL = Object.prototype.hasOwnProperty.call(dLocks, pid) ? dLocks[pid] : null;
    const sL = Object.prototype.hasOwnProperty.call(sLocks, pid) ? sLocks[pid] : null;
    const dLocked = dL === true;
    const sLocked = sL === true;
    const dSlot = dLocked ? _cleanSlot((draft[keys.slots] || {})[pid]) : null;
    const sSlot = sLocked ? _cleanSlot((saved[keys.slots] || {})[pid]) : null;
    const dScore = dLocked ? _cleanScore((draft[keys.scores] || {})[pid]) : null;
    const sScore = sLocked ? _cleanScore((saved[keys.scores] || {})[pid]) : null;
    const dLabel = (dLocked && dScore !== null) ? _cleanLabel((draft[keys.labels] || {})[pid]) : null;
    const sLabel = (sLocked && sScore !== null) ? _cleanLabel((saved[keys.labels] || {})[pid]) : null;
    return dL !== sL || dSlot !== sSlot || dScore !== sScore || dLabel !== sLabel;
  }

  function _sideHasDiffs(draft, saved, side) {
    if (!draft || !saved) return false;
    const keys = _sideKeys(side);
    const pids = new Set([
      ...Object.keys(draft[keys.locks] || {}),
      ...Object.keys(saved[keys.locks] || {}),
      ...Object.keys(draft[keys.slots] || {}),
      ...Object.keys(saved[keys.slots] || {}),
      ...Object.keys(draft[keys.scores] || {}),
      ...Object.keys(saved[keys.scores] || {}),
      ...Object.keys(draft[keys.labels] || {}),
      ...Object.keys(saved[keys.labels] || {}),
    ]);
    for (const pid of pids) {
      if (_playerEntryDiffers(draft, saved, side, pid)) return true;
    }
    return false;
  }

  function draftHasDiffs(draft, saved) {
    return _sideHasDiffs(draft, saved, "my") || _sideHasDiffs(draft, saved, "opp");
  }

  function buildBatchItemsFromDraft(draft, saved, side) {
    const keys = _sideKeys(side);
    const dLocks = draft[keys.locks] || {};
    const dSlots = draft[keys.slots] || {};
    const dScores = draft[keys.scores] || {};
    const dLabels = draft[keys.labels] || {};
    const pids = new Set([
      ...Object.keys(dLocks),
      ...Object.keys((saved && saved[keys.locks]) || {}),
      ...Object.keys(dSlots),
      ...Object.keys((saved && saved[keys.slots]) || {}),
      ...Object.keys(dScores),
      ...Object.keys((saved && saved[keys.scores]) || {}),
      ...Object.keys(dLabels),
      ...Object.keys((saved && saved[keys.labels]) || {}),
    ]);
    const items = [];
    for (const pid of pids) {
      if (!_playerEntryDiffers(draft, saved, side, pid)) continue;
      const dL = Object.prototype.hasOwnProperty.call(dLocks, pid) ? dLocks[pid] : null;
      const dLocked = dL === true;
      const sc = dLocked ? _cleanScore(dScores[pid]) : null;
      items.push({
        player_id: String(pid),
        locked: dL,
        slot: dLocked ? _cleanSlot(dSlots[pid]) : null,
        score: sc,
        game_label: (dLocked && sc !== null) ? _cleanLabel(dLabels[pid]) : null,
      });
    }
    return items;
  }

  function getPendingLockSummary() {
    const isSim = state.lockMode === "simulate";
    const draft = isSim ? state.simDraft : state.saveDraft;
    const base = isSim ? (state.simAppliedDraft || state.savedLockState) : state.savedLockState;
    if (!draft || !base) {
      return { mode: state.lockMode, total: 0, myCount: 0, oppCount: 0 };
    }
    const myCount = buildBatchItemsFromDraft(draft, base, "my").length;
    const oppCount = buildBatchItemsFromDraft(draft, base, "opp").length;
    return { mode: state.lockMode, total: myCount + oppCount, myCount, oppCount };
  }

  function _formatPendingChangesSummary(draft, base, maxNames = 3) {
    if (!draft || !base) return "";
    const items = [];
    ["my", "opp"].forEach((side) => {
      const keys = _sideKeys(side);
      const rows = (state.activeTableRows && state.activeTableRows[side]) || [];
      const rowMap = new Map(rows.map((r) => [String(r.player_id), r]));
      const pids = new Set([
        ...Object.keys(draft[keys.locks] || {}),
        ...Object.keys(base[keys.locks] || {}),
      ]);
      pids.forEach((pid) => {
        if (!_playerEntryDiffers(draft, base, side, pid)) return;
        const r = rowMap.get(String(pid));
        const nm = r ? shortPlayerSurname(r.player_name) : `#${pid}`;
        const dL = Object.prototype.hasOwnProperty.call(draft[keys.locks] || {}, pid) ? draft[keys.locks][pid] : null;
        if (dL === true) {
          const sl = _cleanSlot((draft[keys.slots] || {})[pid]);
          items.push(`${side === "opp" ? "Opp: " : ""}${nm}${sl ? ` → ${sl}` : ""}`);
        } else {
          items.push(`${side === "opp" ? "Opp: " : ""}Unlock ${nm}`);
        }
      });
    });
    if (!items.length) return "";
    const shown = items.slice(0, maxNames).join(", ");
    const extra = items.length > maxNames ? ` +${items.length - maxNames}` : "";
    return `${shown}${extra}`;
  }

  function syncDecisionLedgerStagedUI() {
    const view = document.getElementById("view-gameday");
    if (!view) return;
    const isSim = state.lockMode === "simulate";
    const draft = isSim ? state.simDraft : state.saveDraft;
    const base = isSim ? (state.simAppliedDraft || state.savedLockState) : state.savedLockState;
    view.querySelectorAll(".gd-ledger-row[data-ledger-pid]").forEach((rowEl) => {
      const pid = String(rowEl.dataset.ledgerPid || "");
      const differs = Boolean(draft && base && _playerEntryDiffers(draft, base, "my", pid));
      const dL = (draft && draft.myLocks && Object.prototype.hasOwnProperty.call(draft.myLocks, pid)) ? draft.myLocks[pid] : null;
      const isStagedLock = Boolean(differs && dL === true);
      rowEl.classList.toggle("is-staged", isStagedLock);
      const cta = rowEl.querySelector(".gd-ledger-main .gd-ledger-cta.sim-lock-btn, .gd-ledger-main .gd-ledger-cta.whatif-lock-btn");
      if (cta) {
        if (!cta.dataset.origLabel) cta.dataset.origLabel = cta.textContent || "";
        cta.classList.toggle("is-staged-btn", isStagedLock);
        cta.setAttribute("aria-pressed", isStagedLock ? "true" : "false");
        if (isStagedLock) {
          cta.textContent = isSim ? "✓ Sim" : "✓ Staged";
          cta.title = "Click to unstage this change";
        } else {
          cta.textContent = cta.dataset.origLabel;
          cta.removeAttribute("title");
        }
      }
      const drawerLockBtn = rowEl.querySelector(".gd-ledger-drawer .sim-lock-btn, .gd-ledger-drawer .whatif-lock-btn");
      if (drawerLockBtn) {
        if (!drawerLockBtn.dataset.origLabel) drawerLockBtn.dataset.origLabel = drawerLockBtn.textContent || "";
        drawerLockBtn.classList.toggle("is-staged-btn", isStagedLock);
        drawerLockBtn.setAttribute("aria-pressed", isStagedLock ? "true" : "false");
        drawerLockBtn.textContent = isStagedLock
          ? (isSim ? "✓ Unstage Sim Lock" : "✓ Unstage Lock")
          : drawerLockBtn.dataset.origLabel;
      }
    });
  }

  function updatePendingLockUI() {
    const { mode, total, myCount, oppCount } = getPendingLockSummary();
    const isSim = mode === "simulate";
    const lockDisabled = IS_STATIC || state.simBusy;
    const syncSectionBtns = (saveId, discardId, count) => {
      const saveBtn = document.getElementById(saveId);
      const discBtn = document.getElementById(discardId);
      if (saveBtn) {
        saveBtn.disabled = lockDisabled || count === 0;
        if (isSim) {
          saveBtn.textContent = count > 0 ? `🧪 Run Simulation (${count})` : "🧪 Run Simulation";
          saveBtn.classList.remove("btn-primary");
          saveBtn.classList.toggle("btn-sim", count > 0);
        } else {
          saveBtn.textContent = count > 0 ? `💾 Save & Recalculate (${count})` : "💾 Save & Recalculate";
          saveBtn.classList.remove("btn-sim");
          saveBtn.classList.toggle("btn-primary", count > 0);
        }
      }
      if (discBtn) {
        discBtn.disabled = lockDisabled || count === 0;
        discBtn.classList.toggle("hidden", count === 0);
      }
    };
    syncSectionBtns("save-locks-btn-my", "discard-locks-btn-my", total);
    syncSectionBtns("save-locks-btn-opp", "discard-locks-btn-opp", oppCount > 0 ? oppCount : total);

    const bar = document.getElementById("pending-locks-bar");
    const msgEl = document.getElementById("pending-locks-msg");
    const barSave = document.getElementById("pending-save-btn");
    const barDisc = document.getElementById("pending-discard-btn");
    if (bar) {
      bar.classList.toggle("hidden", total === 0 || IS_STATIC);
      bar.classList.toggle("is-sim", isSim);
    }
    if (msgEl) {
      const activeDraft = isSim ? state.simDraft : state.saveDraft;
      const activeBase = isSim ? (state.simAppliedDraft || state.savedLockState) : state.savedLockState;
      const named = _formatPendingChangesSummary(activeDraft, activeBase, 3);
      if (named) {
        msgEl.textContent = isSim
          ? `${total} what-if: ${named}`
          : `${total} unsaved: ${named}`;
      } else {
        const parts = [];
        if (myCount > 0) parts.push(`${myCount} yours`);
        if (oppCount > 0) parts.push(`${oppCount} opp`);
        const suffix = parts.length ? ` (${parts.join(" · ")})` : "";
        msgEl.textContent = isSim
          ? `${total} pending what-if ${total === 1 ? "change" : "changes"}${suffix}`
          : `${total} unsaved lock ${total === 1 ? "change" : "changes"}${suffix}`;
      }
    }
    if (barSave) {
      barSave.disabled = lockDisabled || total === 0;
      if (isSim) {
        barSave.textContent = total > 0 ? `🧪 Run Sim (${total})` : "🧪 Run Sim";
        barSave.classList.remove("btn-primary");
        barSave.classList.add("btn-sim");
      } else {
        barSave.textContent = total > 0 ? `💾 Save (${total})` : "💾 Save";
        barSave.classList.remove("btn-sim");
        barSave.classList.add("btn-primary");
      }
    }
    if (barDisc) {
      barDisc.disabled = lockDisabled || total === 0;
    }
    syncDecisionLedgerStagedUI();
  }

  function _findOptionLabel(options, value) {
    if (!Array.isArray(options) || !value) return "";
    const hit = options.find((o) => String(o && typeof o === "object" ? o.value : o) === String(value));
    if (!hit) return "";
    return typeof hit === "object" ? String(hit.label ?? hit.value ?? "") : String(hit);
  }

  function _syncRowDomFromDraft(side, row, trEl) {
    const pid = String(row.player_id);
    const targetTr = trEl || document.querySelector(`${side === "opp" ? "#gd-opp-table" : "#gd-matrix-table"} [data-pid="${CSS.escape ? CSS.escape(pid) : pid}"]`);
    if (!targetTr) return;
    targetTr.classList.toggle("st-row-dirty", Boolean(row._dirty && !row._dirtySim));
    targetTr.classList.toggle("st-row-sim-dirty", Boolean(row._dirty && row._dirtySim));

    const cb = targetTr.querySelector(".st-checkbox");
    if (cb) {
      cb.checked = Boolean(row.locked);
      const toggleLbl = cb.closest(".lock-card-toggle");
      if (toggleLbl) {
        toggleLbl.classList.toggle("is-checked", Boolean(row.locked));
        const txtEl = toggleLbl.querySelector(".lock-card-toggle-txt");
        if (txtEl) txtEl.textContent = row.locked ? "Locked" : "Lock";
      }
    }

    const slotSel = targetTr.querySelector('select[data-col-key="locked_slot"]');
    if (slotSel) {
      const sv = row.locked_slot ? String(row.locked_slot) : "";
      slotSel.value = sv;
      slotSel.classList.toggle("pinned-slot", Boolean(sv));
    }

    const gameSel = targetTr.querySelector('select[data-col-key="lock_game_value"]');
    if (gameSel) {
      const gv = row.lock_game_value ? String(row.lock_game_value) : "";
      if (gv && ![...gameSel.options].some((o) => o.value === gv)) {
        const optEl = document.createElement("option");
        optEl.value = gv;
        optEl.textContent = _findOptionLabel(row.game_options, gv) || `${row.locked_score} FPTS (${row.locked_game_label || "Earlier Game"})`;
        const customOpt = [...gameSel.options].find((o) => o.value === "__CUSTOM__");
        if (customOpt) gameSel.insertBefore(optEl, customOpt);
        else gameSel.appendChild(optEl);
      }
      gameSel.value = gv;
      gameSel.classList.toggle("pinned-slot", Boolean(gv));
    }
  }

  function _resolveLockGameValue(row, scoreVal, labelVal) {
    const sc = _cleanScore(scoreVal);
    if (sc === null) return "";
    const lbl = _cleanLabel(labelVal) || "Earlier Game";
    if (Array.isArray(row.game_options)) {
      const hitExact = row.game_options.find((o) => {
        if (!o || o.value === "__CUSTOM__") return false;
        const val = String(o.value || "");
        const idx = val.indexOf("|");
        if (idx < 0) return false;
        const osc = Number(val.slice(0, idx));
        const olbl = val.slice(idx + 1);
        return olbl === lbl && Math.abs(osc - sc) <= 0.15;
      });
      if (hitExact) return String(hitExact.value);
      const hitScore = row.game_options.find((o) => {
        if (!o || o.value === "__CUSTOM__") return false;
        const val = String(o.value || "");
        const idx = val.indexOf("|");
        if (idx < 0) return false;
        return Math.abs(Number(val.slice(0, idx)) - sc) <= 0.15;
      });
      if (hitScore) return String(hitScore.value);
      const optVal = `${sc.toFixed(1)}|${lbl}`;
      const customIdx = row.game_options.findIndex((o) => o && o.value === "__CUSTOM__");
      const newOpt = { value: optVal, label: `${lbl} (${sc.toFixed(1)})` };
      if (customIdx >= 0) row.game_options.splice(customIdx, 0, newOpt);
      else row.game_options.push(newOpt);
      return optVal;
    }
    return `${sc.toFixed(1)}|${lbl}`;
  }

  function _hydrateRowsFromDraft(side, rows, draft, base, isSim) {
    if (!Array.isArray(rows) || !draft || !base) return rows;
    const keys = _sideKeys(side);
    rows.forEach((row) => {
      const pid = String(row.player_id);
      const differs = _playerEntryDiffers(draft, base, side, pid);
      row._dirty = differs;
      row._dirtySim = Boolean(differs && isSim);
      if (!differs) return;
      const dL = Object.prototype.hasOwnProperty.call(draft[keys.locks] || {}, pid) ? draft[keys.locks][pid] : null;
      const isChecked = dL === true;
      row.locked = isChecked;
      if (isChecked) {
        const sVal = _cleanSlot((draft[keys.slots] || {})[pid]);
        const scVal = _cleanScore((draft[keys.scores] || {})[pid]);
        const lblVal = scVal !== null ? _cleanLabel((draft[keys.labels] || {})[pid]) : null;
        row.locked_slot = sVal || "";
        row.locked_score = scVal;
        row.locked_game_label = lblVal || "";
        row.lock_game_value = scVal !== null ? _resolveLockGameValue(row, scVal, lblVal) : "";
      } else {
        row.locked_slot = "";
        row.locked_score = null;
        row.locked_game_label = "";
        row.lock_game_value = "";
      }
    });
    return rows;
  }

  function stageTableLockEdit(side, row, patch, trEl = null) {
    if (!row || IS_STATIC || state.simBusy) return;
    const isSim = state.lockMode === "simulate";
    const draft = isSim ? ensureSimDraft() : ensureSaveDraft();
    const base = isSim ? (state.simAppliedDraft || state.savedLockState) : state.savedLockState;
    const pid = String(row.player_id);
    const keys = _sideKeys(side);

    const curHasKey = Object.prototype.hasOwnProperty.call(draft[keys.locks] || {}, pid);
    const curState = {
      checked: Boolean(row.locked),
      explicitUnlock: curHasKey ? (draft[keys.locks][pid] === false) : false,
      slot: row.locked_slot ? String(row.locked_slot).trim().toUpperCase() : null,
      score: (row.locked_score !== null && row.locked_score !== undefined && Number.isFinite(Number(row.locked_score))) ? Number(row.locked_score) : null,
      game_label: row.locked_game_label ? String(row.locked_game_label).trim() : null,
      lock_game_value: row.lock_game_value ? String(row.lock_game_value) : "",
    };

    const next = { ...curState, ...patch };
    if (!next.checked) {
      next.slot = null;
      next.score = null;
      next.game_label = null;
      next.lock_game_value = "";
    }

    const slotClean = next.checked ? _cleanSlot(next.slot) : null;
    const scoreClean = next.checked ? _cleanScore(next.score) : null;
    const labelClean = (next.checked && scoreClean !== null) ? (_cleanLabel(next.game_label) || "Earlier Game") : null;
    const gameValClean = (next.checked && scoreClean !== null)
      ? (next.lock_game_value || _resolveLockGameValue(row, scoreClean, labelClean))
      : "";

    applyLockUpdateToDraft(
      draft,
      side,
      pid,
      next.checked,
      slotClean,
      Boolean(next.explicitUnlock),
      scoreClean,
      labelClean
    );

    row.locked = Boolean(next.checked);
    row.locked_slot = slotClean || "";
    row.locked_score = scoreClean;
    row.locked_game_label = labelClean || "";
    row.lock_game_value = gameValClean;

    const differs = _playerEntryDiffers(draft, base, side, pid);
    row._dirty = differs;
    row._dirtySim = Boolean(differs && isSim);

    _syncRowDomFromDraft(side, row, trEl);
    updatePendingLockUI();
  }

  function _switchToSimModeStaged() {
    if (state.lockMode === "simulate") return;
    const carried = state.saveDraft && draftHasDiffs(state.saveDraft, state.savedLockState)
      ? cloneLockBundle(state.saveDraft)
      : cloneLockBundle(state.savedLockState);
    state.lockMode = "simulate";
    state.simDraft = carried;
    state.simAppliedDraft = cloneLockBundle(state.savedLockState);
    state.saveDraft = null;
    const view = document.getElementById("view-gameday");
    const openStates = view ? [...view.querySelectorAll("details")].map((d) => d.open) : [];
    const base = state.simMatchupData || state.cache[_savedGameDayKey()] || state.lastRenderedGameDayData;
    if (base) {
      renderGameDay(base);
      _restoreDetailsState(view, openStates);
    }
  }

  function stageCardLockEdit(side, playerId, slotVal, forceSimMode = false, gamePatch = null) {
    if (IS_STATIC || state.simBusy) return;
    if (forceSimMode && state.lockMode !== "simulate") {
      _switchToSimModeStaged();
    }
    const rowsList = (state.activeTableRows && state.activeTableRows[side]) || [];
    const row = rowsList.find((r) => String(r.player_id) === String(playerId));
    const scoreClean = gamePatch && gamePatch.score != null ? _cleanScore(gamePatch.score) : null;
    const labelClean = gamePatch && gamePatch.game_label ? _cleanLabel(gamePatch.game_label) : null;
    const valClean = gamePatch && gamePatch.lock_game_value ? String(gamePatch.lock_game_value) : null;
    if (!row) {
      if (state.lockMode === "simulate") {
        simulateSingleLock(side, playerId, true, scoreClean, slotVal || null, labelClean);
      } else {
        persistAndReloadLock(side === "opp" ? state.oppRosterId : state.myRosterId, playerId, true, scoreClean, slotVal || null, labelClean);
      }
      return;
    }
    const slotClean = _cleanSlot(slotVal || row.locked_slot || null);
    const patch = { checked: true, explicitUnlock: false, slot: slotClean };
    if (scoreClean !== null) {
      patch.score = scoreClean;
      patch.game_label = labelClean || "Earlier Game";
      patch.lock_game_value = valClean || `${scoreClean.toFixed(1)}|${patch.game_label}`;
    }
    stageTableLockEdit(side, row, patch, null);
    const isSim = state.lockMode === "simulate";
    const slotMsg = slotClean ? ` → ${slotClean}` : "";
    const ptsMsg = scoreClean !== null ? ` (${scoreClean.toFixed(1)})` : "";
    showToast(`Staged ${row.player_name}${ptsMsg}${slotMsg} — click ${isSim ? "Run Sim" : "Save"} when ready.`);
  }

  function stageCardUnlockEdit(side, playerId, forceSimMode = false) {
    if (IS_STATIC || state.simBusy) return;
    if (forceSimMode && state.lockMode !== "simulate") {
      _switchToSimModeStaged();
    }
    const rowsList = (state.activeTableRows && state.activeTableRows[side]) || [];
    const row = rowsList.find((r) => String(r.player_id) === String(playerId));
    if (!row) {
      if (state.lockMode === "simulate") {
        simulateSingleLock(side, playerId, false, null, null, null);
      } else {
        persistAndReloadLock(side === "opp" ? state.oppRosterId : state.myRosterId, playerId, false, null, null, null);
      }
      return;
    }
    const explicitUnlock = Boolean(row.detected_earlier_lock);
    stageTableLockEdit(
      side,
      row,
      { checked: false, explicitUnlock, slot: null, score: null, game_label: null, lock_game_value: "" },
      null
    );
    const isSim = state.lockMode === "simulate";
    showToast(`Staged unlock for ${row.player_name} — click ${isSim ? "Run Sim" : "Save"} when ready.`);
  }

  function unstageCardLockEdit(side, playerId) {
    if (IS_STATIC || state.simBusy) return;
    const isSim = state.lockMode === "simulate";
    const draft = isSim ? state.simDraft : state.saveDraft;
    const base = isSim ? (state.simAppliedDraft || state.savedLockState) : state.savedLockState;
    if (!draft || !base) return;
    const pid = String(playerId);
    const keys = _sideKeys(side);
    const restoreKey = (dictKey) => {
      if (Object.prototype.hasOwnProperty.call(base[dictKey] || {}, pid)) {
        draft[dictKey][pid] = base[dictKey][pid];
      } else {
        delete draft[dictKey][pid];
      }
    };
    restoreKey(keys.locks);
    restoreKey(keys.slots);
    restoreKey(keys.scores);
    restoreKey(keys.labels);

    const rowsList = (state.activeTableRows && state.activeTableRows[side]) || [];
    const row = rowsList.find((r) => String(r.player_id) === pid);
    if (row) {
      const bL = Object.prototype.hasOwnProperty.call(base[keys.locks] || {}, pid) ? base[keys.locks][pid] : null;
      const isChecked = bL === true;
      row.locked = isChecked;
      row.locked_slot = isChecked ? (_cleanSlot((base[keys.slots] || {})[pid]) || "") : "";
      row.locked_score = isChecked ? _cleanScore((base[keys.scores] || {})[pid]) : null;
      row.locked_game_label = (isChecked && row.locked_score !== null) ? (_cleanLabel((base[keys.labels] || {})[pid]) || "") : "";
      row.lock_game_value = (isChecked && row.locked_score !== null) ? _resolveLockGameValue(row, row.locked_score, row.locked_game_label) : "";
      row._dirty = false;
      row._dirtySim = false;
      _syncRowDomFromDraft(side, row, null);
    }
    updatePendingLockUI();
    showToast(`Unstaged ${row ? row.player_name : "player"}.`);
  }

  function stagePlanLocks(locksList, planLabel, forceSimMode = false) {
    if (IS_STATIC || state.simBusy || !Array.isArray(locksList) || locksList.length === 0) return;
    if (forceSimMode && state.lockMode !== "simulate") {
      _switchToSimModeStaged();
    }
    const rowsList = (state.activeTableRows && state.activeTableRows.my) || [];
    const isSim = state.lockMode === "simulate";
    const draft = isSim ? ensureSimDraft() : ensureSaveDraft();
    let stagedCount = 0;
    locksList.forEach((l) => {
      const pid = String(l.player_id);
      const row = rowsList.find((r) => String(r.player_id) === pid);
      const patch = {
        checked: true,
        explicitUnlock: false,
        slot: l.slot || null,
      };
      if (l.score !== undefined && l.score !== null) {
        patch.score = l.score;
        patch.game_label = l.game_label || "Earlier Game";
      }
      if (row) {
        stageTableLockEdit("my", row, patch, null);
      } else {
        applyLockUpdateToDraft(draft, "my", pid, true, l.slot || null, false, patch.score ?? null, patch.game_label ?? null);
      }
      stagedCount += 1;
    });
    updatePendingLockUI();
    showToast(`Staged ${stagedCount} ${stagedCount === 1 ? "lock" : "locks"} from ${planLabel || "plan"} — click ${isSim ? "Run Simulation" : "Save & Recalculate"} when ready.`);
  }

  async function savePendingLocksAndRecalc() {
    if (state.simBusy || !state.saveDraft) return;
    const myItems = buildBatchItemsFromDraft(state.saveDraft, state.savedLockState, "my");
    const oppItems = state.oppRosterId != null ? buildBatchItemsFromDraft(state.saveDraft, state.savedLockState, "opp") : [];
    const totalCount = myItems.length + oppItems.length;
    if (totalCount === 0) {
      updatePendingLockUI();
      return;
    }
    if (!(await _requireSignInForAction("save locks"))) return;
    state.simBusy = true;
    const view = document.getElementById("view-gameday");
    const pill = document.getElementById("top-win-pill");
    const prevPillText = pill ? pill.textContent : "";
    const prevPillClass = pill ? pill.className : "win-pill hidden";
    if (pill) {
      pill.textContent = "💾 Saving & Recalculating...";
      pill.className = "win-pill";
    }
    setLockControlsDisabled(view, true);
    const openStates = view ? [...view.querySelectorAll("details")].map((d) => d.open) : [];

    try {
      if (myItems.length > 0 && state.myRosterId != null) {
        await apiPostOrPutLocks(
          "PUT",
          { league_id: state.leagueId, week: state.week || null, roster_id: state.myRosterId, locks: myItems },
          "/api/locks/batch"
        );
      }
      if (oppItems.length > 0 && state.oppRosterId != null) {
        await apiPostOrPutLocks(
          "PUT",
          { league_id: state.leagueId, week: state.week || null, roster_id: state.oppRosterId, locks: oppItems },
          "/api/locks/batch"
        );
      }
      invalidateLockDependentCaches();
      resetSimulationState();
      const key = _savedGameDayKey();
      const data = await apiPost("/api/matchup", {
        league_id: state.leagueId,
        week: state.week || null,
        user: state.user,
        slot_sims: state.simWorlds,
      });
      state.cache[key] = data;
      renderGameDay(data);
      _restoreDetailsState(view, openStates);
      showToast(`Saved ${totalCount} lock ${totalCount === 1 ? "change" : "changes"} & recalculated matchup.`);
    } catch (err) {
      if (pill) {
        pill.textContent = prevPillText || "WIN —";
        pill.className = prevPillClass;
      }
      showErrorBanner(err.message, () => savePendingLocksAndRecalc());
      showToast(err.message, true);
    } finally {
      state.simBusy = false;
      setLockControlsDisabled(view, false);
    }
  }

  function runPendingSimulation() {
    if (state.simBusy || !state.simDraft) return;
    runLockSimulation(cloneLockBundle(state.simDraft));
  }

  function discardPendingEdits() {
    if (state.simBusy) return;
    const view = document.getElementById("view-gameday");
    const openStates = view ? [...view.querySelectorAll("details")].map((d) => d.open) : [];
    const savedKey = _savedGameDayKey();
    if (state.lockMode === "simulate") {
      state.simDraft = cloneLockBundle(state.simAppliedDraft || state.savedLockState);
      const baseData = state.simMatchupData || state.cache[savedKey] || state.lastRenderedGameDayData;
      if (baseData) {
        renderGameDay(baseData);
        _restoreDetailsState(view, openStates);
      } else {
        updatePendingLockUI();
      }
      showToast("Discarded unsimulated what-if edits.");
    } else {
      state.saveDraft = null;
      const baseData = state.cache[savedKey] || state.lastRenderedGameDayData;
      if (baseData) {
        renderGameDay(baseData);
        _restoreDetailsState(view, openStates);
      } else {
        updatePendingLockUI();
      }
      showToast("Discarded unsaved lock changes.");
    }
  }

  function setLockControlsDisabled(view, disabled) {
    if (!view) return;
    view.querySelectorAll(LOCK_INTERACTIVE_SELECTOR).forEach((el) => {
      if (disabled) {
        el.disabled = true;
      } else if (IS_STATIC) {
        el.disabled = true;
        el.title = STATIC_LOCK_TIP;
      } else if ((!el.title || !el.title.includes("Auto-locked")) && el.dataset.noOptions !== "1") {
        el.disabled = false;
      }
    });
    if (!disabled) {
      updatePendingLockUI();
    }
  }

  function _restoreDetailsState(view, openStates) {
    if (view && openStates && openStates.length) {
      [...view.querySelectorAll("details")].forEach((d, i) => {
        if (openStates[i]) d.open = true;
      });
    }
  }

  function _fmtSigned(val, decimals = 1, suffix = "") {
    if (val === null || val === undefined || !Number.isFinite(Number(val))) return "—";
    const n = Number(val);
    const sign = n > 0 ? "+" : "";
    return `${sign}${n.toFixed(decimals)}${suffix}`;
  }

  function _deltaPillHtml(val, decimals = 1, suffix = "", opts = {}) {
    if (val === null || val === undefined || !Number.isFinite(Number(val))) return "";
    const n = Number(val);
    const eps = Math.pow(10, -decimals) * 0.4;
    let cls = "neutral";
    if (Math.abs(n) > eps) {
      if (opts.mode === "sd") {
        cls = n < 0 ? "tight" : "neutral";
      } else if (opts.invert) {
        cls = n < 0 ? "pos" : "neg";
      } else {
        cls = n > 0 ? "pos" : "neg";
      }
    }
    const label = opts.prefix ? `${opts.prefix} ` : "";
    return `<span class="kpi-delta-pill ${cls}">${escapeHtml(label + _fmtSigned(n, decimals, suffix))}</span>`;
  }

  function _setBgSyncPill(active, label = "Refreshing live data…") {
    let pill = document.getElementById("bg-sync-pill");
    if (!active) {
      if (pill) pill.classList.add("hidden");
      return;
    }
    if (!pill) {
      const host = document.querySelector(".topbar-left");
      if (!host) return;
      pill = document.createElement("div");
      pill.id = "bg-sync-pill";
      pill.className = "bg-sync-pill";
      pill.setAttribute("role", "status");
      pill.setAttribute("aria-live", "polite");
      pill.innerHTML = `<span class="bg-sync-dot" aria-hidden="true"></span><span class="bg-sync-lbl"></span>`;
      host.appendChild(pill);
    }
    const lbl = pill.querySelector(".bg-sync-lbl");
    if (lbl) lbl.textContent = label;
    pill.classList.remove("hidden");
  }

  function _triggerBackgroundRevalidate(params, onRefreshed) {
    if (IS_STATIC) return;
    const lid = params.league_id || state.leagueId || "";
    const wk = params.week || state.week || "live";
    const usr = params.user || state.user || "";
    const rKey = `${lid}:${wk}:${usr}`;
    if (state._revalidatingKeys[rKey]) return;
    state._revalidatingKeys[rKey] = true;
    _setBgSyncPill(true, "Refreshing live data…");
    fetch("/api/cache/revalidate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        league_id: params.league_id || null,
        week: params.week || null,
        user: params.user || null,
        slot_sims: params.slot_sims || state.simWorlds || null,
        sync_boxscores: false,
      }),
    })
      .then((res) => (res.ok ? res.json() : null))
      .then(async (payload) => {
        if (!payload || !payload.refreshed) return;
        const stillSameScope =
          String(state.leagueId || "") === String(params.league_id || state.leagueId || "") &&
          String(state.week || "live") === String(wk) &&
          String(state.user || "") === String(usr);
        const hasOpenModal = Boolean(document.querySelector("dialog[open]"));
        if (stillSameScope && state.lockMode !== "simulate" && !hasOpenModal && typeof onRefreshed === "function") {
          await onRefreshed(payload);
        }
      })
      .catch(() => {})
      .finally(() => {
        delete state._revalidatingKeys[rKey];
        if (!Object.keys(state._revalidatingKeys).length) _setBgSyncPill(false);
      });
  }

  async function loadGameDay(force = false, opts = {}) {
    const key = _savedGameDayKey();
    if (!force && state.lockMode === "simulate" && state.simMatchupData) {
      renderGameDay(state.simMatchupData);
      return;
    }
    if (!force && state.cache[key]) {
      renderGameDay(state.cache[key]);
      return;
    }
    if (!force && state.simBusy) return;
    if (force) {
      resetSimulationState();
      if (state.gdSubTab === "gameplan") {
        delete state.cache[`guide:${state.leagueId}:${state.week}:${state.user}`];
      }
    }
    const seq = ++state.gamedaySeq;
    state.simBusy = true;

    const view = document.getElementById("view-gameday");
    const hasExisting = Boolean(view && (view.querySelector(".gd-scoreboard-band") || view.querySelector(".hero-grid")));
    const pill = document.getElementById("top-win-pill");
    const prevPillText = pill ? pill.textContent : "";
    const prevPillClass = pill ? pill.className : "win-pill hidden";

    if (!hasExisting || force) {
      if (!opts.silent) setSkeleton("gameday");
      if (!opts.silent && pill) pill.textContent = "⏳ Loading...";
    } else if (!opts.silent) {
      if (pill) pill.textContent = "⏳ Updating...";
      setLockControlsDisabled(view, true);
    }
    const openStates = hasExisting && !force
      ? [...view.querySelectorAll("details")].map((d) => d.open)
      : [];

    try {
      const data = await apiPost("/api/matchup", {
        league_id: state.leagueId,
        week: state.week || null,
        user: state.user,
        slot_sims: state.simWorlds,
      }, opts);
      if (seq !== state.gamedaySeq) return;
      state.cache[key] = data;
      renderGameDay(data);
      _restoreDetailsState(view, openStates);
      _hydrateSimHistoryForScope(data);
      if (data && data.cache_meta && data.cache_meta.needs_revalidate && !opts.silent) {
        _triggerBackgroundRevalidate(
          { league_id: state.leagueId, week: state.week || null, user: state.user, slot_sims: state.simWorlds },
          async () => {
            delete state.cache[key];
            if (state.activeTab === "gameday" && state.lockMode !== "simulate" && !state.simBusy) {
              await loadGameDay(true, { silent: true });
            }
          }
        );
      }
    } catch (err) {
      if (seq !== state.gamedaySeq) return;
      if (err && (err.isTabCancelled || (err.cause && err.cause.isTabCancelled))) {
        if (pill) {
          pill.textContent = prevPillText || "WIN —";
          pill.className = prevPillClass;
        }
        return;
      }
      if (pill) {
        pill.textContent = prevPillText || "WIN —";
        pill.className = prevPillClass;
      }
      if (hasExisting && state.cache[key]) {
        renderGameDay(state.cache[key]);
        _restoreDetailsState(view, openStates);
      } else if (view) {
        view.innerHTML = `<div class="glass-card"><div class="kpi-lbl kpi-neg">Load Error</div><div class="call-why">${escapeHtml(err.message)}</div></div>`;
      }
      showErrorBanner(err.message, () => loadGameDay(true));
      showToast(err.message, true);
    } finally {
      if (seq === state.gamedaySeq) {
        state.simBusy = false;
        setLockControlsDisabled(view, false);
      }
    }
  }

  async function runLockSimulation(nextDraft, opts = {}) {
    if (state.simBusy) return;
    const view = document.getElementById("view-gameday");
    const openStates = view ? [...view.querySelectorAll("details")].map((d) => d.open) : [];
    const savedKey = _savedGameDayKey();
    const prevMode = opts.prevMode ?? state.lockMode;
    const prevDraft = opts.prevDraft ?? (state.simDraft ? cloneLockBundle(state.simDraft) : null);
    const prevSimData = opts.prevSimData ?? state.simMatchupData;

    state.lockMode = "simulate";

    if (!draftHasDiffs(nextDraft, state.savedLockState)) {
      state.simDraft = cloneLockBundle(nextDraft);
      state.simAppliedDraft = null;
      state.simMatchupData = null;
      if (state.cache[savedKey]) {
        renderGameDay(state.cache[savedKey]);
        _restoreDetailsState(view, openStates);
      }
      if (opts.revertedToBaseToast) {
        showToast("No simulated changes remaining — showing saved baseline.");
      }
      return;
    }

    state.simBusy = true;
    const pill = document.getElementById("top-win-pill");
    const prevPillText = pill ? pill.textContent : "";
    const prevPillClass = pill ? pill.className : "win-pill hidden";
    if (pill) {
      pill.textContent = "🧪 Simulating...";
      pill.className = "win-pill sim";
    }
    setLockControlsDisabled(view, true);

    try {
      const data = await apiPost(
        "/api/matchup",
        {
          league_id: state.leagueId,
          week: state.week || null,
          user: state.user,
          slot_sims: state.simWorlds,
          simulate: true,
          locked_overrides: nextDraft.myLocks,
          opp_locked_overrides: nextDraft.oppLocks,
          locked_slots: nextDraft.mySlots,
          opp_locked_slots: nextDraft.oppSlots,
          locked_scores: nextDraft.myScores,
          opp_locked_scores: nextDraft.oppScores,
          locked_game_labels: nextDraft.myLabels,
          opp_locked_game_labels: nextDraft.oppLabels,
        },
        { progressKey: "simulate" }
      );
      state.simDraft = cloneLockBundle(nextDraft);
      state.simAppliedDraft = cloneLockBundle(nextDraft);
      state.simMatchupData = data;
      recordSimHistoryEntry(nextDraft, data);
      renderGameDay(data);
      _restoreDetailsState(view, openStates);
      if (opts.successToast) showToast(opts.successToast);
    } catch (err) {
      state.lockMode = prevMode;
      state.simDraft = prevDraft;
      state.simMatchupData = prevSimData;
      if (pill) {
        pill.textContent = prevPillText || "WIN —";
        pill.className = prevPillClass;
      }
      const fallback = prevSimData || state.cache[savedKey];
      if (view && fallback) {
        renderGameDay(fallback);
        _restoreDetailsState(view, openStates);
      }
      showErrorBanner(err.message, () => runLockSimulation(nextDraft, opts));
      showToast(err.message, true);
    } finally {
      state.simBusy = false;
      setLockControlsDisabled(view, false);
    }
  }

  function simulateSingleLock(
    side,
    playerId,
    checked,
    cbEl = null,
    slotVal = null,
    selEl = null,
    explicitUnlock = false,
    scoreVal = null,
    gameLabelVal = null
  ) {
    if (state.simBusy) {
      if (cbEl) cbEl.checked = !checked;
      return;
    }
    const prevMode = state.lockMode;
    const prevDraft = state.simDraft ? cloneLockBundle(state.simDraft) : null;
    const prevSimData = state.simMatchupData;
    const nextDraft = cloneLockBundle(ensureSimDraft());
    applyLockUpdateToDraft(nextDraft, side, playerId, checked, slotVal, explicitUnlock, scoreVal, gameLabelVal);
    runLockSimulation(nextDraft, {
      prevMode,
      prevDraft,
      prevSimData,
      revertedToBaseToast: true,
    });
  }

  function simulateHolisticPlan(locksList, planLabel) {
    if (!Array.isArray(locksList) || locksList.length === 0 || state.simBusy) return;
    const prevMode = state.lockMode;
    const prevDraft = state.simDraft ? cloneLockBundle(state.simDraft) : null;
    const prevSimData = state.simMatchupData;
    const nextDraft = cloneLockBundle(ensureSimDraft());
    // Reset only my team's simulated overrides to saved disk state so prior plan sims don't linger
    nextDraft.myLocks = { ...(state.savedLockState.myLocks || {}) };
    nextDraft.mySlots = { ...(state.savedLockState.mySlots || {}) };
    nextDraft.myScores = { ...(state.savedLockState.myScores || {}) };
    nextDraft.myLabels = { ...(state.savedLockState.myLabels || {}) };
    locksList.forEach((l) => {
      applyLockUpdateToDraft(
        nextDraft,
        "my",
        String(l.player_id),
        true,
        l.slot || null,
        false,
        l.score !== undefined ? l.score : null,
        l.game_label || null
      );
    });
    runLockSimulation(nextDraft, {
      prevMode,
      prevDraft,
      prevSimData,
      successToast: `Simulated ${planLabel || "lock plan"} (not saved).`,
    });
  }

  function revertSingleSimChange(side, playerId) {
    if (state.simBusy) return;
    const pid = String(playerId);
    const keys = _sideKeys(side);
    const nextDraft = cloneLockBundle(ensureSimDraft());
    const saved = state.savedLockState || {};
    ["locks", "slots", "scores", "labels"].forEach((k) => {
      const prop = keys[k];
      if (Object.prototype.hasOwnProperty.call(saved[prop] || {}, pid)) {
        nextDraft[prop][pid] = saved[prop][pid];
      } else {
        delete nextDraft[prop][pid];
      }
    });
    state.simDraft = nextDraft;
    if (!draftHasDiffs(nextDraft, state.savedLockState)) {
      const view = document.getElementById("view-gameday");
      const openStates = view ? [...view.querySelectorAll("details")].map((d) => d.open) : [];
      state.simAppliedDraft = null;
      state.simMatchupData = null;
      if (state.cache[_savedGameDayKey()]) {
        renderGameDay(state.cache[_savedGameDayKey()]);
        _restoreDetailsState(view, openStates);
      }
      showToast("No simulated changes remaining — showing saved baseline.");
      return;
    }
    const rowsList = (state.activeTableRows && state.activeTableRows[side]) || [];
    const row = rowsList.find((r) => String(r.player_id) === pid);
    if (row) {
      const base = state.simAppliedDraft || state.savedLockState;
      const dL = Object.prototype.hasOwnProperty.call(nextDraft[keys.locks] || {}, pid) ? nextDraft[keys.locks][pid] : null;
      const isChecked = dL === true;
      row.locked = isChecked;
      row.locked_slot = isChecked ? (_cleanSlot((nextDraft[keys.slots] || {})[pid]) || "") : "";
      row.locked_score = isChecked ? _cleanScore((nextDraft[keys.scores] || {})[pid]) : null;
      row.locked_game_label = (isChecked && row.locked_score !== null) ? (_cleanLabel((nextDraft[keys.labels] || {})[pid]) || "") : "";
      row.lock_game_value = (isChecked && row.locked_score !== null) ? _resolveLockGameValue(row, row.locked_score, row.locked_game_label) : "";
      row._dirty = _playerEntryDiffers(nextDraft, base, side, pid);
      row._dirtySim = Boolean(row._dirty);
      _syncRowDomFromDraft(side, row, null);
    }
    updatePendingLockUI();
    showToast(`Staged revert for ${row ? row.player_name : "player"} — click Run Simulation to update.`);
  }

  function resetOppSimulation() {
    if (state.simBusy) return;
    const prevMode = state.lockMode;
    const prevDraft = state.simDraft ? cloneLockBundle(state.simDraft) : null;
    const prevSimData = state.simMatchupData;
    const nextDraft = cloneLockBundle(ensureSimDraft());
    nextDraft.oppLocks = { ...(state.savedLockState.oppLocks || {}) };
    nextDraft.oppSlots = { ...(state.savedLockState.oppSlots || {}) };
    nextDraft.oppScores = { ...(state.savedLockState.oppScores || {}) };
    nextDraft.oppLabels = { ...(state.savedLockState.oppLabels || {}) };
    runLockSimulation(nextDraft, {
      prevMode,
      prevDraft,
      prevSimData,
      revertedToBaseToast: true,
      successToast: "Cleared simulated opponent locks.",
    });
  }

  function discardSimulation(exitMode = true) {
    const view = document.getElementById("view-gameday");
    const openStates = view ? [...view.querySelectorAll("details")].map((d) => d.open) : [];
    const hadDiffs = Boolean(state.simMatchupData && state.simMatchupData.simulation_delta && state.simMatchupData.simulation_delta.has_changes);
    state.simMatchupData = null;
    state.simAppliedDraft = null;
    state.simActiveId = null;
    state.saveDraft = null;
    if (exitMode) {
      state.lockMode = "save";
      state.simDraft = null;
    } else {
      state.simDraft = cloneLockBundle(state.savedLockState);
    }
    const baseData = state.cache[_savedGameDayKey()];
    if (baseData) {
      renderGameDay(baseData);
      _restoreDetailsState(view, openStates);
    } else {
      loadGameDay(true);
    }
    if (hadDiffs) {
      showToast(exitMode ? "Discarded unsaved simulation — back to Save mode." : "Reset simulated locks to saved baseline.");
    }
  }

  async function commitSimulatedLocks() {
    if (state.simBusy || !state.simDraft) return;
    const myItems = buildBatchItemsFromDraft(state.simDraft, state.savedLockState, "my");
    const oppItems = state.oppRosterId != null ? buildBatchItemsFromDraft(state.simDraft, state.savedLockState, "opp") : [];
    const totalCount = myItems.length + oppItems.length;
    if (totalCount === 0) {
      discardSimulation(true);
      return;
    }
    if (!(await _requireSignInForAction("save simulated locks"))) return;
    state.simBusy = true;
    const view = document.getElementById("view-gameday");
    const pill = document.getElementById("top-win-pill");
    const prevPillText = pill ? pill.textContent : "";
    const prevPillClass = pill ? pill.className : "win-pill hidden";
    if (pill) {
      pill.textContent = "💾 Saving Simulated Locks...";
      pill.className = "win-pill";
    }
    setLockControlsDisabled(view, true);
    const openStates = view ? [...view.querySelectorAll("details")].map((d) => d.open) : [];

    try {
      if (myItems.length > 0 && state.myRosterId != null) {
        await apiPostOrPutLocks(
          "PUT",
          { league_id: state.leagueId, week: state.week || null, roster_id: state.myRosterId, locks: myItems },
          "/api/locks/batch"
        );
      }
      if (oppItems.length > 0 && state.oppRosterId != null) {
        await apiPostOrPutLocks(
          "PUT",
          { league_id: state.leagueId, week: state.week || null, roster_id: state.oppRosterId, locks: oppItems },
          "/api/locks/batch"
        );
      }
      invalidateLockDependentCaches();
      resetSimulationState();
      const key = _savedGameDayKey();
      const data = await apiPost("/api/matchup", {
        league_id: state.leagueId,
        week: state.week || null,
        user: state.user,
        slot_sims: state.simWorlds,
      });
      state.cache[key] = data;
      renderGameDay(data);
      _restoreDetailsState(view, openStates);
      showToast(`Saved ${totalCount} simulated lock change${totalCount === 1 ? "" : "s"}.`);
    } catch (err) {
      if (pill) {
        pill.textContent = prevPillText || "WIN —";
        pill.className = prevPillClass;
      }
      const fallback = state.simMatchupData || state.cache[_savedGameDayKey()];
      if (view && fallback) {
        renderGameDay(fallback);
        _restoreDetailsState(view, openStates);
      }
      showErrorBanner(err.message, () => commitSimulatedLocks());
      showToast(err.message, true);
    } finally {
      state.simBusy = false;
      setLockControlsDisabled(view, false);
    }
  }

  async function persistAndReloadLock(
    rosterId,
    playerId,
    checked,
    cbEl = null,
    slotVal = null,
    selEl = null,
    explicitUnlock = false,
    scoreVal = null,
    gameLabelVal = null
  ) {
    if (rosterId == null || state.simBusy) return;
    state.simBusy = true;
    const view = document.getElementById("view-gameday");
    const pill = document.getElementById("top-win-pill");
    const prevPillText = pill ? pill.textContent : "";
    const prevPillClass = pill ? pill.className : "win-pill hidden";
    if (pill) pill.textContent = "💾 Saving...";
    setLockControlsDisabled(view, true);
    const openStates = view ? [...view.querySelectorAll("details")].map((d) => d.open) : [];
    const slotClean = _cleanSlot(slotVal);
    const lockedPayload = checked ? true : (explicitUnlock ? false : null);
    const hasScore = checked && scoreVal !== null && scoreVal !== undefined && Number.isFinite(Number(scoreVal));
    const scorePayload = hasScore ? Number(scoreVal) : null;
    const labelPayload = (hasScore && gameLabelVal) ? String(gameLabelVal).trim() : null;

    try {
      await apiPostOrPutLocks("PUT", {
        league_id: state.leagueId,
        week: state.week || null,
        roster_id: rosterId,
        player_id: String(playerId),
        locked: lockedPayload,
        slot: checked ? slotClean : null,
        score: scorePayload,
        game_label: labelPayload,
      });
      invalidateLockDependentCaches();
      resetSimulationState();
      const key = _savedGameDayKey();
      const data = await apiPost("/api/matchup", {
        league_id: state.leagueId,
        week: state.week || null,
        user: state.user,
        slot_sims: state.simWorlds,
      });
      state.cache[key] = data;
      renderGameDay(data);
      _restoreDetailsState(view, openStates);
    } catch (err) {
      if (cbEl) cbEl.checked = !checked;
      if (pill) {
        pill.textContent = prevPillText || "WIN —";
        pill.className = prevPillClass;
      }
      const key = _savedGameDayKey();
      if (view && state.cache[key]) renderGameDay(state.cache[key]);
      showErrorBanner(err.message, () => persistAndReloadLock(rosterId, playerId, checked, cbEl, slotVal, selEl, explicitUnlock, scoreVal, gameLabelVal));
      showToast(err.message, true);
    } finally {
      state.simBusy = false;
      setLockControlsDisabled(view, false);
    }
  }

  function handleLockSelectChange(side, rosterId, row, val, selEl, col) {
    const trEl = selEl ? selEl.closest("[data-pid]") : null;
    if (col && col.key === "lock_game_value") {
      if (val === "__CUSTOM__") {
        const defaultTxt = row.locked_score != null
          ? String(row.locked_score)
          : (row.current_score != null ? String(row.current_score) : "");
        const entered = window.prompt(
          `Enter exact locked FPTS for ${row.player_name} (e.g. an earlier game this week):`,
          defaultTxt
        );
        if (entered === null || !entered.trim()) {
          if (selEl) selEl.value = row.lock_game_value || "";
          return;
        }
        const parsed = Number(entered.trim());
        if (!Number.isFinite(parsed) || parsed < 0) {
          showToast("Enter a valid non-negative fantasy point score.", true);
          if (selEl) selEl.value = row.lock_game_value || "";
          return;
        }
        const rounded = Math.round(parsed * 10) / 10;
        const optVal = _resolveLockGameValue(row, rounded, "Earlier Game");
        stageTableLockEdit(
          side,
          row,
          { checked: true, explicitUnlock: false, score: rounded, game_label: "Earlier Game", lock_game_value: optVal },
          trEl
        );
        return;
      }
      if (val && val.includes("|")) {
        const idx = val.indexOf("|");
        const sc = Number(val.slice(0, idx));
        const lbl = val.slice(idx + 1);
        stageTableLockEdit(
          side,
          row,
          {
            checked: true,
            explicitUnlock: false,
            score: Number.isFinite(sc) ? sc : null,
            game_label: lbl || "Earlier Game",
            lock_game_value: val,
          },
          trEl
        );
        return;
      }
      stageTableLockEdit(
        side,
        row,
        { checked: Boolean(row.locked), score: null, game_label: null, lock_game_value: "" },
        trEl
      );
      return;
    }

    if (val) {
      stageTableLockEdit(
        side,
        row,
        { checked: true, explicitUnlock: false, slot: val },
        trEl
      );
    } else {
      stageTableLockEdit(
        side,
        row,
        { checked: Boolean(row.locked), slot: null },
        trEl
      );
    }
  }

  async function applyHolisticPlan(rosterId, locksList, planLabel) {
    if (rosterId == null || !Array.isArray(locksList) || locksList.length === 0 || state.simBusy) return;
    if (!(await _requireSignInForAction("apply this lock plan"))) return;
    state.simBusy = true;
    const view = document.getElementById("view-gameday");
    const pill = document.getElementById("top-win-pill");
    const prevPillText = pill ? pill.textContent : "";
    const prevPillClass = pill ? pill.className : "win-pill hidden";
    if (pill) pill.textContent = "💾 Applying Plan...";
    setLockControlsDisabled(view, true);
    const openStates = view ? [...view.querySelectorAll("details")].map((d) => d.open) : [];

    try {
      await apiPostOrPutLocks("PUT", {
        league_id: state.leagueId,
        week: state.week || null,
        roster_id: rosterId,
        locks: locksList.map((l) => ({
          player_id: String(l.player_id),
          locked: true,
          slot: l.slot || null,
        })),
      }, "/api/locks/batch");
      invalidateLockDependentCaches();
      resetSimulationState();
      const key = _savedGameDayKey();
      const data = await apiPost("/api/matchup", {
        league_id: state.leagueId,
        week: state.week || null,
        user: state.user,
        slot_sims: state.simWorlds,
      });
      state.cache[key] = data;
      renderGameDay(data);
      _restoreDetailsState(view, openStates);
      showToast(`Applied ${planLabel || "lock plan"} (${locksList.length} locks saved).`);
    } catch (err) {
      if (pill) {
        pill.textContent = prevPillText || "WIN —";
        pill.className = prevPillClass;
      }
      const key = _savedGameDayKey();
      if (view && state.cache[key]) renderGameDay(state.cache[key]);
      showErrorBanner(err.message, () => applyHolisticPlan(rosterId, locksList, planLabel));
      showToast(err.message, true);
    } finally {
      state.simBusy = false;
      setLockControlsDisabled(view, false);
    }
  }

  async function apiPostOrPutLocks(method, body, endpoint = "/api/locks") {
    const ok = await _requireSignInForAction("save locks");
    if (!ok) {
      const authErr = new Error("Sign in with Google to save locks.");
      authErr.handled = true;
      throw authErr;
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 25000);
    const pTok = startActionProgress("lock");
    let hadErr = false;
    try {
      let authHeaders = await _getAuthHeaders(false);
      let res = await fetch(endpoint, {
        method,
        headers: { "Content-Type": "application/json", ...authHeaders },
        body: JSON.stringify(body),
        signal: ctrl.signal,
      });
      if (res.status === 401 && window.LockInAuth && window.LockInAuth.isSignedIn()) {
        const freshHeaders = await _getAuthHeaders(true);
        if (freshHeaders && freshHeaders.Authorization) {
          authHeaders = freshHeaders;
          res = await fetch(endpoint, {
            method,
            headers: { "Content-Type": "application/json", ...authHeaders },
            body: JSON.stringify(body),
            signal: ctrl.signal,
          });
        }
      }
      if (!res.ok) throw new Error(await _parseFetchError(res, { method, url: endpoint }));
      clearErrorBanner();
      return await res.json();
    } catch (err) {
      hadErr = true;
      throw new Error(friendlyErrorMessage(err));
    } finally {
      clearTimeout(timer);
      finishActionProgress(pTok, hadErr);
    }
  }

  async function clearSavedLocks(rosterId, label) {
    if (state.simBusy) return;
    if (!(await _requireSignInForAction("clear saved locks"))) return;
    state.simBusy = true;
    const view = document.getElementById("view-gameday");
    const pill = document.getElementById("top-win-pill");
    const prevPillText = pill ? pill.textContent : "";
    const prevPillClass = pill ? pill.className : "win-pill hidden";
    if (pill) pill.textContent = "⏳ Clearing...";
    setLockControlsDisabled(view, true);
    const openStates = view ? [...view.querySelectorAll("details")].map((d) => d.open) : [];
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 25000);
    try {
      const q = qs({ league_id: state.leagueId, week: state.week || null, roster_id: rosterId });
      const endpoint = `/api/locks?${q}`;
      let authHeaders = await _getAuthHeaders(false);
      let res = await fetch(endpoint, { method: "DELETE", headers: authHeaders, signal: ctrl.signal });
      if (res.status === 401 && window.LockInAuth && window.LockInAuth.isSignedIn()) {
        const freshHeaders = await _getAuthHeaders(true);
        if (freshHeaders && freshHeaders.Authorization) {
          authHeaders = freshHeaders;
          res = await fetch(endpoint, { method: "DELETE", headers: authHeaders, signal: ctrl.signal });
        }
      }
      if (!res.ok) throw new Error(await _parseFetchError(res, { method: "DELETE", url: endpoint }));
      clearErrorBanner();
      invalidateLockDependentCaches();
      resetSimulationState();
      const key = _savedGameDayKey();
      const data = await apiPost("/api/matchup", {
        league_id: state.leagueId,
        week: state.week || null,
        user: state.user,
        slot_sims: state.simWorlds,
      });
      state.cache[key] = data;
      renderGameDay(data);
      _restoreDetailsState(view, openStates);
      showToast(`Cleared saved locks (${label}).`);
    } catch (err) {
      if (pill) {
        pill.textContent = prevPillText || "WIN —";
        pill.className = prevPillClass;
      }
      showErrorBanner(err.message, () => clearSavedLocks(rosterId, label));
      showToast(err.message, true);
    } finally {
      clearTimeout(timer);
      state.simBusy = false;
      setLockControlsDisabled(view, false);
    }
  }

  function _renderSimWorkbenchBanner(simDelta, data) {
    if (!simDelta || !simDelta.has_changes) return "";
    const nChanges = Number(simDelta.n_changes || 0);
    const wpB = simDelta.win_prob_before != null ? `${(simDelta.win_prob_before * 100).toFixed(1)}%` : "—";
    const wpA = simDelta.win_prob_after != null ? `${(simDelta.win_prob_after * 100).toFixed(1)}%` : "—";
    const rngB = (simDelta.win_prob_low_before != null && simDelta.win_prob_high_before != null)
      ? `${Math.round(simDelta.win_prob_low_before * 100)}–${Math.round(simDelta.win_prob_high_before * 100)}%`
      : null;
    const rngA = (simDelta.win_prob_low_after != null && simDelta.win_prob_high_after != null)
      ? `${Math.round(simDelta.win_prob_low_after * 100)}–${Math.round(simDelta.win_prob_high_after * 100)}%`
      : null;

    const cards = [
      `
        <div class="sim-delta-card">
          <div class="sim-delta-lbl">Win Probability</div>
          <div class="sim-delta-row">
            <span class="sim-delta-vals">${wpB}<span class="sim-arrow">→</span>${wpA}</span>
            ${_deltaPillHtml(simDelta.win_prob_delta_pct, 1, "%")}
          </div>
          ${(rngB && rngA) ? `<div class="sim-delta-sub">Range: ${rngB} → ${rngA}</div>` : ""}
        </div>`,
      `
        <div class="sim-delta-card">
          <div class="sim-delta-lbl">${escapeHtml(data.my.display_name)} EV</div>
          <div class="sim-delta-row">
            <span class="sim-delta-vals">${Number(simDelta.my_ev_before).toFixed(1)}<span class="sim-arrow">→</span>${Number(simDelta.my_ev_after).toFixed(1)}</span>
            ${_deltaPillHtml(simDelta.my_ev_delta, 1)}
          </div>
          <div class="sim-delta-sub">P10–P90: ${Number(simDelta.my_p10_before).toFixed(0)}–${Number(simDelta.my_p90_before).toFixed(0)} → ${Number(simDelta.my_p10_after).toFixed(0)}–${Number(simDelta.my_p90_after).toFixed(0)}</div>
        </div>`,
      `
        <div class="sim-delta-card">
          <div class="sim-delta-lbl">Your Volatility (SD)</div>
          <div class="sim-delta-row">
            <span class="sim-delta-vals">${Number(simDelta.my_sd_before).toFixed(1)}<span class="sim-arrow">→</span>${Number(simDelta.my_sd_after).toFixed(1)}</span>
            ${_deltaPillHtml(simDelta.my_sd_delta, 1, "", { mode: "sd" })}
          </div>
          <div class="sim-delta-sub">Lower SD = tighter locked floor</div>
        </div>`,
    ];

    if (data.opp && simDelta.margin_before != null && simDelta.margin_after != null) {
      cards.push(`
        <div class="sim-delta-card">
          <div class="sim-delta-lbl">Expected Margin</div>
          <div class="sim-delta-row">
            <span class="sim-delta-vals">${_fmtSigned(simDelta.margin_before, 1)}<span class="sim-arrow">→</span>${_fmtSigned(simDelta.margin_after, 1)}</span>
            ${_deltaPillHtml(simDelta.margin_delta, 1)}
          </div>
          ${(simDelta.margin_sd_before != null && simDelta.margin_sd_after != null)
            ? `<div class="sim-delta-sub">Margin SD: ±${Number(simDelta.margin_sd_before).toFixed(1)} → ±${Number(simDelta.margin_sd_after).toFixed(1)}</div>`
            : ""}
        </div>`);
      cards.push(`
        <div class="sim-delta-card">
          <div class="sim-delta-lbl">${escapeHtml(data.opp.display_name)} EV</div>
          <div class="sim-delta-row">
            <span class="sim-delta-vals">${Number(simDelta.opp_ev_before).toFixed(1)}<span class="sim-arrow">→</span>${Number(simDelta.opp_ev_after).toFixed(1)}</span>
            ${_deltaPillHtml(simDelta.opp_ev_delta, 1, "", { invert: true })}
          </div>
          <div class="sim-delta-sub">SD: ${Number(simDelta.opp_sd_before).toFixed(1)} → ${Number(simDelta.opp_sd_after).toFixed(1)}</div>
        </div>`);
    }

    const changePills = (simDelta.changes || []).map((c) => {
      const sideTag = c.side === "opp" ? "Opp · " : "";
      let meta = "";
      if (c.action === "unlock") {
        meta = "Unlock";
      } else {
        const slotTxt = c.display_slot ? `→ ${c.display_slot}` : "";
        const scoreTxt = c.display_score != null ? `(${Number(c.display_score).toFixed(1)})` : "";
        const lblTxt = c.game_label ? ` ${c.game_label}` : "";
        meta = `${c.action === "modify" ? "Update" : "Lock"} ${slotTxt} ${scoreTxt}${lblTxt}`.replace(/\s+/g, " ").trim();
      }
      return `
        <span class="sim-change-pill">
          <span>${escapeHtml(sideTag + c.player_name)}</span>
          <span class="sim-ch-meta">${escapeHtml(meta)}</span>
          <button type="button" class="sim-revert-chip-btn" data-side="${escapeHtml(c.side)}" data-pid="${escapeHtml(c.player_id)}" aria-label="Revert simulated change for ${escapeHtml(c.player_name)}" title="Revert ${escapeHtml(c.player_name)} to saved state">×</button>
        </span>`;
    }).join("");

    return `
      <div class="sim-workbench-banner" role="status" aria-live="polite">
        <div class="sim-wb-head">
          <div class="sim-wb-title-row">
            <span class="badge badge-sim">🧪 SIMULATED — NOT SAVED</span>
            <span class="sim-wb-title">What-If Impact (${nChanges} staged change${nChanges === 1 ? "" : "s"})</span>
            <span class="sim-wb-sub">Nothing has been written to disk</span>
          </div>
          <div class="sim-wb-actions">
            ${state.simHistory.length > 0 ? `<button type="button" class="btn btn-sm btn-ghost" id="sim-jump-compare-btn">Compare (${state.simHistory.length}) ↓</button>` : ""}
            <button type="button" class="btn btn-sm btn-emerald" id="sim-commit-btn">💾 Save Simulated Locks (${nChanges})</button>
            <button type="button" class="btn btn-sm btn-ghost" id="sim-discard-btn">↩️ Discard &amp; Reset</button>
          </div>
        </div>
        <div class="sim-delta-grid">${cards.join("")}</div>
        <div class="sim-changes-list">
          <span class="sim-changes-lbl">Staged:</span>
          ${changePills}
        </div>
      </div>`;
  }


  // =========================================================================
  // WAVE A — Sports Cockpit Helpers (Tunnel Nightcast Palette)
  // =========================================================================
  let _supportsDisplayTransitionCache;
  function _canTransitionDisplay() {
    if (_supportsDisplayTransitionCache !== undefined) return _supportsDisplayTransitionCache;
    if (!window.CSS || !CSS.supports || !CSS.supports("transition-behavior", "allow-discrete") || !document.body) {
      return false;
    }
    const probe = document.createElement("div");
    probe.style.cssText = "transition: display 1s allow-discrete !important; display: block;";
    document.body.appendChild(probe);
    getComputedStyle(probe).display;
    probe.style.display = "none";
    _supportsDisplayTransitionCache = getComputedStyle(probe).display === "block";
    probe.remove();
    return _supportsDisplayTransitionCache;
  }

  function _supportsTopLayerExit() {
    return Boolean(window.CSS && CSS.supports && CSS.supports("overlay", "auto") && _canTransitionDisplay());
  }

  function _resetSheetDragStyles(dlg) {
    if (!dlg) return;
    dlg.style.transform = "";
    dlg.style.transition = "";
    dlg.style.removeProperty("--sheet-drag-fade");
    dlg.classList.remove("is-dragging", "is-snap-back");
    dlg.removeAttribute("data-closing");
  }

  function _isSheetAtScrollTop(dlg, target) {
    if ((dlg.scrollTop || 0) > 1) return false;
    let el = target instanceof Element ? target : null;
    while (el && el !== dlg) {
      if ((el.scrollTop || 0) > 1) {
        const oy = window.getComputedStyle(el).overflowY;
        if ((oy === "auto" || oy === "scroll" || oy === "overlay") && el.scrollHeight > el.clientHeight + 1) {
          return false;
        }
      }
      el = el.parentElement;
    }
    return true;
  }

  function _isDragExcludedControl(target) {
    return Boolean(
      target instanceof Element &&
      target.closest('input, textarea, select, [contenteditable="true"], .pc-stage')
    );
  }

  const _wiredSheetIds = new Set();
  function _wireSheetDialog(dlgId) {
    if (_wiredSheetIds.has(dlgId)) return;
    const dlg = document.getElementById(dlgId);
    if (!dlg) return;
    _wiredSheetIds.add(dlgId);

    dlg.addEventListener("close", () => {
      _resetSheetDragStyles(dlg);
      dlg.returnValue = "";
    });

    dlg.addEventListener("cancel", (e) => {
      if (!_supportsTopLayerExit()) {
        e.preventDefault();
        _closeSheetDialog(dlgId);
      }
    });

    if (!("closedBy" in HTMLDialogElement.prototype)) {
      let pressedOutside = false;
      const outside = (e) => {
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      dlg.addEventListener("pointerdown", (e) => { pressedOutside = outside(e); });
      dlg.addEventListener("pointerup", (e) => {
        if (pressedOutside && outside(e)) _closeSheetDialog(dlgId);
      });
    }

    let suppressClickUntil = 0;
    dlg.addEventListener("click", (e) => {
      if (suppressClickUntil > performance.now()) {
        suppressClickUntil = 0;
        e.preventDefault();
        e.stopPropagation();
      }
    }, true);

    const applyDragOffset = (offsetPx) => {
      const clamped = Math.max(0, offsetPx);
      dlg.style.transform = `translateY(${clamped.toFixed(1)}px)`;
      const fade = Math.max(0.25, 1 - clamped / 260);
      dlg.style.setProperty("--sheet-drag-fade", fade.toFixed(3));
    };

    const settleDrag = (offsetPx, velocityPxPerMs) => {
      const dismissThreshold = Math.min(125, (dlg.offsetHeight || 500) * 0.22);
      dlg.classList.remove("is-dragging");
      if (offsetPx > dismissThreshold || (offsetPx > 32 && velocityPxPerMs > 0.42)) {
        const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        if (reduced) {
          _resetSheetDragStyles(dlg);
          if (dlg.open) dlg.close("swipe");
          return;
        }
        dlg.style.transition = "transform 190ms cubic-bezier(0.32, 0.72, 0, 1)";
        dlg.style.transform = "translateY(100%)";
        dlg.style.setProperty("--sheet-drag-fade", "0");
        setTimeout(() => {
          if (dlg.open) {
            if (typeof dlg.close === "function") dlg.close("swipe");
            else dlg.removeAttribute("open");
          }
          _resetSheetDragStyles(dlg);
        }, 195);
      } else {
        dlg.classList.add("is-snap-back");
        dlg.style.transform = "";
        dlg.style.removeProperty("--sheet-drag-fade");
        setTimeout(() => dlg.classList.remove("is-snap-back"), 220);
      }
    };

    // Dedicated Touch Events path so pulling down from anywhere in the sheet body works smoothly
    // even over buttons/cards and when transitioning seamlessly out of scrolling back to top.
    let touchId = null;
    let tStartX = 0;
    let tStartY = 0;
    let tPrevY = 0;
    let tPrevTime = 0;
    let tStartTarget = null;
    let tStartedOnGrip = false;
    let tMode = "idle"; // "idle" | "undecided" | "scroll" | "horizontal" | "drag"
    let tDragAnchorY = 0;
    let tDragOffset = 0;
    let tRecentVy = 0;

    const resetTouch = () => {
      touchId = null;
      tStartTarget = null;
      tStartedOnGrip = false;
      tMode = "idle";
      tDragOffset = 0;
      tRecentVy = 0;
    };

    const findTouch = (touchList, id) => {
      for (let i = 0; i < touchList.length; i++) {
        if (touchList[i].identifier === id) return touchList[i];
      }
      return null;
    };

    dlg.addEventListener("touchstart", (e) => {
      if (!dlg.open || dlg.hasAttribute("data-closing") || e.touches.length !== 1) return;
      if (_isDragExcludedControl(e.target)) return;
      const t = e.touches[0];
      const r = dlg.getBoundingClientRect();
      if (t.clientY < r.top || t.clientY > r.bottom) return;

      touchId = t.identifier;
      tStartX = t.clientX;
      tStartY = t.clientY;
      tPrevY = t.clientY;
      tPrevTime = performance.now();
      tStartTarget = e.target;
      tStartedOnGrip = Boolean(
        e.target instanceof Element &&
        e.target.closest(".ck-sheet-handle-bar, .ck-hero-band, .ck-sheet-hdr")
      );
      tMode = "undecided";
      tDragAnchorY = t.clientY;
      tDragOffset = 0;
      tRecentVy = 0;
    }, { passive: true });

    dlg.addEventListener("touchmove", (e) => {
      if (touchId == null) return;
      if (e.touches.length > 1) {
        const wasDrag = tMode === "drag";
        const offset = tDragOffset;
        const vy = tRecentVy;
        resetTouch();
        if (wasDrag) settleDrag(offset, vy);
        return;
      }
      const t = findTouch(e.touches, touchId);
      if (!t) return;

      const dx = t.clientX - tStartX;
      const dy = t.clientY - tStartY;
      const stepDy = t.clientY - tPrevY;
      const now = performance.now();
      const dt = Math.max(8, now - tPrevTime);
      const instVy = stepDy / dt;
      tRecentVy = tRecentVy * 0.45 + instVy * 0.55;

      if (tMode === "undecided") {
        if (Math.abs(dx) < 6 && Math.abs(dy) < 6) {
          tPrevY = t.clientY;
          tPrevTime = now;
          return;
        }
        if (Math.abs(dx) > Math.abs(dy) * 1.15) {
          tMode = "horizontal";
        } else if (dy > 0 && (tStartedOnGrip || _isSheetAtScrollTop(dlg, tStartTarget))) {
          tMode = "drag";
          tDragAnchorY = t.clientY;
          dlg.classList.remove("is-snap-back");
          dlg.classList.add("is-dragging");
          if (e.cancelable) e.preventDefault();
        } else {
          tMode = "scroll";
        }
      } else if (tMode === "scroll") {
        if (stepDy > 0 && _isSheetAtScrollTop(dlg, tStartTarget) && e.cancelable) {
          tMode = "drag";
          tDragAnchorY = t.clientY;
          dlg.classList.remove("is-snap-back");
          dlg.classList.add("is-dragging");
          e.preventDefault();
        }
      } else if (tMode === "drag") {
        if (e.cancelable) e.preventDefault();
        tDragOffset = Math.max(0, t.clientY - tDragAnchorY);
        applyDragOffset(tDragOffset);
      }

      tPrevY = t.clientY;
      tPrevTime = now;
    }, { passive: false });

    const finishTouch = (e) => {
      if (touchId == null) return;
      if (e.touches && findTouch(e.touches, touchId)) return;
      const wasDrag = tMode === "drag";
      const offset = tDragOffset;
      const vy = tRecentVy;
      resetTouch();
      if (wasDrag) {
        if (offset > 6) suppressClickUntil = performance.now() + 320;
        settleDrag(offset, vy);
      }
    };

    dlg.addEventListener("touchend", finishTouch, { passive: true });
    dlg.addEventListener("touchcancel", finishTouch, { passive: true });

    // Mouse / pen Pointer Events path (touch is handled above to avoid conflicts)
    let tracking = false;
    let dragging = false;
    let activePointerId = null;
    let startX = 0;
    let startY = 0;
    let dragAnchorY = 0;
    let prevY = 0;
    let prevTime = 0;
    let startedOnGrip = false;
    let startTarget = null;
    let dragOffset = 0;
    let recentVy = 0;

    const resetGesture = () => {
      tracking = false;
      dragging = false;
      activePointerId = null;
      startTarget = null;
      dragOffset = 0;
      recentVy = 0;
    };

    dlg.addEventListener("pointerdown", (e) => {
      if (e.pointerType === "touch") return;
      if (!dlg.open || dlg.hasAttribute("data-closing")) return;
      if (e.isPrimary === false || (e.pointerType === "mouse" && e.button !== 0)) return;
      const target = e.target;
      if (!(target instanceof Element)) return;
      if (_isDragExcludedControl(target)) return;
      const r = dlg.getBoundingClientRect();
      if (e.clientY < r.top || e.clientY > r.bottom) return;

      startedOnGrip = Boolean(target.closest(".ck-sheet-handle-bar, .ck-hero-band, .ck-sheet-hdr"));
      if (!startedOnGrip && !_isSheetAtScrollTop(dlg, target)) return;

      tracking = true;
      dragging = false;
      activePointerId = e.pointerId;
      startTarget = target;
      startX = e.clientX;
      startY = e.clientY;
      dragAnchorY = e.clientY;
      prevY = e.clientY;
      prevTime = performance.now();
      dragOffset = 0;
      recentVy = 0;
    });

    dlg.addEventListener("pointermove", (e) => {
      if (!tracking || e.pointerId !== activePointerId) return;
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;
      const stepDy = e.clientY - prevY;
      const now = performance.now();
      const dt = Math.max(8, now - prevTime);
      recentVy = recentVy * 0.45 + (stepDy / dt) * 0.55;

      if (!dragging) {
        if (dy < -8 && !startedOnGrip) {
          resetGesture();
          return;
        }
        if (dy > 8 && Math.abs(dy) > Math.abs(dx) * 1.25) {
          if (!startedOnGrip && !_isSheetAtScrollTop(dlg, startTarget)) {
            resetGesture();
            return;
          }
          dragging = true;
          dragAnchorY = e.clientY;
          dlg.classList.remove("is-snap-back");
          dlg.classList.add("is-dragging");
          try { dlg.setPointerCapture(e.pointerId); } catch (_) {}
        } else {
          prevY = e.clientY;
          prevTime = now;
          return;
        }
      }

      if (dragging) {
        if (e.cancelable) e.preventDefault();
        dragOffset = Math.max(0, e.clientY - dragAnchorY);
        applyDragOffset(dragOffset);
      }
      prevY = e.clientY;
      prevTime = now;
    });

    const finishDrag = (e) => {
      if (!tracking || (activePointerId != null && e.pointerId !== activePointerId)) return;
      const wasDragging = dragging;
      const offset = dragOffset;
      const vy = recentVy;
      resetGesture();
      if (!wasDragging) return;
      if (offset > 6) suppressClickUntil = performance.now() + 320;
      settleDrag(offset, vy);
    };

    dlg.addEventListener("pointerup", finishDrag);
    dlg.addEventListener("pointercancel", finishDrag);
  }

  async function _closeSheetDialog(dlgId) {
    const dlg = document.getElementById(dlgId);
    if (!dlg || !dlg.open || dlg.hasAttribute("data-closing")) return;
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!reduced && !_supportsTopLayerExit()) {
      dlg.setAttribute("data-closing", "");
      const animations = typeof dlg.getAnimations === "function" ? dlg.getAnimations({ subtree: true }) : [];
      if (animations.length > 0) {
        await Promise.race([
          Promise.allSettled(animations.map((a) => a.finished)),
          new Promise((r) => setTimeout(r, 320)),
        ]);
      } else {
        await new Promise((r) => setTimeout(r, 260));
      }
      if (!dlg.hasAttribute("data-closing")) return;
      dlg.removeAttribute("data-closing");
    }
    if (!dlg.open) return;
    if (typeof dlg.close === "function") dlg.close("dismiss");
    else dlg.removeAttribute("open");
  }

  function _wirePlayerInspectorDialog() {
    _wireSheetDialog("player-inspector-dialog");
  }

  function _closePlayerSheet() {
    return _closeSheetDialog("player-inspector-dialog");
  }

  function _hexToRgba(hex, alpha) {
    const h = String(hex || "#38BDF8").replace("#", "");
    const r = parseInt(h.slice(0, 2), 16) || 56;
    const g = parseInt(h.slice(2, 4), 16) || 189;
    const b = parseInt(h.slice(4, 6), 16) || 248;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  function _shortDayName(dateStr) {
    if (!dateStr || !/^\d{4}-\d{2}-\d{2}/.test(String(dateStr))) return "";
    const parts = String(dateStr).slice(0, 10).split("-").map(Number);
    const dt = new Date(Date.UTC(parts[0], parts[1] - 1, parts[2]));
    return ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][dt.getUTCDay()];
  }

  function _getLocalTodayIso() {
    const now = new Date();
    const y = now.getFullYear();
    const m = String(now.getMonth() + 1).padStart(2, "0");
    const d = String(now.getDate()).padStart(2, "0");
    return `${y}-${m}-${d}`;
  }

  function _getCourtRows(data, side = "my") {
    const explicit = side === "opp" ? data.opp_court_rows : data.my_court_rows;
    if (Array.isArray(explicit) && explicit.length) {
      return explicit.map((r) => ({ ...r }));
    }
    const base = Array.isArray(side === "opp" ? data.opp_lock_rows : data.my_lock_rows)
      ? (side === "opp" ? data.opp_lock_rows : data.my_lock_rows).map((r) => ({ ...r }))
      : [];
    const seen = new Set(base.map((r) => String(r.player_id)));
    if (side === "my" && Array.isArray(data.lineup)) {
      data.lineup.forEach((p, idx) => {
        const pid = String(p.player_id || "");
        if (!pid || seen.has(pid)) return;
        seen.add(pid);
        base.push({
          ...p,
          is_starter: idx < 9 && p.slot !== "BN" && p.slot !== "IR",
          is_ir: p.slot === "IR",
          positions: p.positions || [],
          eligible_slots: p.eligible_slots || [],
          rem_games_detail: p.rem_games_detail || [],
          played_games: p.played_games || [],
          current_score: p.sleeper_score > 0 ? p.sleeper_score : null,
          locked: String(p.status || "").toUpperCase().includes("LOCK"),
        });
      });
    }
    return base.map((r, i) => ({
      ...r,
      is_starter: r.is_starter != null ? Boolean(r.is_starter) : (i < 9 && r.slot !== "BN" && r.slot !== "IR"),
      is_ir: r.is_ir != null ? Boolean(r.is_ir) : (r.slot === "IR" || r.sleeper_slot === "IR"),
    }));
  }

  function _playsOnDate(row, dateIso) {
    if (!row || !dateIso) return false;
    const rem = Array.isArray(row.rem_games_detail) ? row.rem_games_detail : [];
    return rem.some((g) => g && g.date && String(g.date).slice(0, 10) === String(dateIso).slice(0, 10));
  }

  function _gameOnDate(row, dateIso) {
    if (!row || !dateIso) return null;
    const rem = Array.isArray(row.rem_games_detail) ? row.rem_games_detail : [];
    return rem.find((g) => g && g.date && String(g.date).slice(0, 10) === String(dateIso).slice(0, 10)) || null;
  }

  function _computeDailyPlanModel(data) {
    const todayDate = String(data.today_date || _getLocalTodayIso()).slice(0, 10);
    const courtRows = _getCourtRows(data, "my");
    const starters = courtRows.filter((r) => r.is_starter && !r.is_ir);
    const bench = courtRows.filter((r) => !r.is_starter && !r.is_ir);
    const decByPid = {};
    (data.decisions || []).forEach((d) => { decByPid[String(d.player_id)] = d; });

    // Build chronological date strip from all remaining schedule dates
    const dateCounts = {};
    courtRows.forEach((r) => {
      (r.rem_games_detail || []).forEach((g) => {
        const dStr = g && g.date ? String(g.date).slice(0, 10) : "";
        if (!dStr) return;
        dateCounts[dStr] = (dateCounts[dStr] || 0) + 1;
      });
    });
    const sortedDates = Object.keys(dateCounts).sort();
    const days = sortedDates.slice(0, 7).map((dStr) => ({
      date: dStr,
      shortDay: _shortDayName(dStr) || dStr.slice(5),
      count: dateCounts[dStr],
      isToday: dStr === todayDate,
    }));
    const targetDate = (state.gdPlanDay && sortedDates.includes(state.gdPlanDay))
      ? state.gdPlanDay
      : (sortedDates.includes(todayDate) ? todayDate : (sortedDates[0] || todayDate));

    const openCalls = (data.decisions || [])
      .filter((d) => d.status === "PLAYED_OPEN")
      .sort((a, b) => (a.recommendation === "LOCK" ? 0 : 1) - (b.recommendation === "LOCK" ? 0 : 1) || Math.abs(b.win_prob_delta || 0) - Math.abs(a.win_prob_delta || 0));

    // Free-roll bench flyers: healthy bench player playing on targetDate eligible for an idle/out/done unlocked starter slot
    const idleReplaceable = starters.filter((s) => {
      if (s.locked || s.auto_locked) return false;
      const st = String(s.status || "").toUpperCase();
      if (st === "PLAYED_OPEN") return false;
      return !_playsOnDate(s, targetDate) || st === "OUT" || st === "WEEK_DONE";
    });
    const freeFlyers = [];
    const usedStarterIds = new Set();
    const flyerMapByPid = {};
    bench
      .filter((b) => !b.locked && String(b.status || "").toUpperCase() !== "OUT" && _playsOnDate(b, targetDate))
      .sort((a, b) => Number(b.ev_total || 0) - Number(a.ev_total || 0))
      .forEach((flyer) => {
        const gToday = _gameOnDate(flyer, targetDate);
        const flyerElig = Array.isArray(flyer.positions) && flyer.positions.length
          ? flyer.positions
          : (flyer.eligible_slots || []);
        const match = idleReplaceable.find((st) => {
          if (usedStarterIds.has(String(st.player_id))) return false;
          const slotName = String(st.slot || "UTIL").toUpperCase();
          return _slotAcceptsPositions(slotName, flyerElig);
        });
        if (match) {
          usedStarterIds.add(String(match.player_id));
          const cutVal = gToday && gToday.ev_cutoff != null
            ? Number(gToday.ev_cutoff)
            : (match.ev_total != null ? Number(match.ev_total) : null);
          freeFlyers.push({
            flyer,
            replaceStarter: match,
            slot: String(match.slot || "UTIL"),
            gameToday: gToday,
            lockCut: cutVal,
          });
          flyerMapByPid[String(flyer.player_id)] = String(match.slot || "UTIL");
        }
      });

    const tonightStarters = starters.filter((s) => !s.locked && String(s.status || "").toUpperCase() !== "OUT" && _playsOnDate(s, targetDate)).map((s) => {
      const g = _gameOnDate(s, targetDate);
      const d = decByPid[String(s.player_id)];
      const cut = (d && d.win_opt_cutoff != null) ? Number(d.win_opt_cutoff) : (g && g.ev_cutoff != null ? Number(g.ev_cutoff) : (s.ev_cutoff != null ? Number(s.ev_cutoff) : null));
      return { row: s, game: g, cut };
    });

    const idleKeepStarters = starters.filter((s) => {
      if (s.locked) return false;
      const st = String(s.status || "").toUpperCase();
      if (st === "OUT" || st === "WEEK_DONE" || st === "PLAYED_OPEN") return false;
      return !_playsOnDate(s, targetDate);
    });

    const lockedStarters = starters.filter((s) => Boolean(s.locked));
    return { todayDate, targetDate, days, openCalls, freeFlyers, flyerMapByPid, tonightStarters, idleKeepStarters, lockedStarters };
  }

  const _LOCK_ICON_SVG = `<svg class="ck-lock-ico" viewBox="0 0 16 16" width="10" height="10" fill="currentColor" aria-hidden="true"><path d="M4.5 7V5a3.5 3.5 0 1 1 7 0v2h.75c.69 0 1.25.56 1.25 1.25v5.5c0 .69-.56 1.25-1.25 1.25h-8.5c-.69 0-1.25-.56-1.25-1.25v-5.5C2.5 7.56 3.06 7 3.75 7h.75Zm1.5 0h4V5a2 2 0 1 0-4 0v2Z"/></svg>`;

  function _tileStateMeta(row, side, flyerSlot, todayDate) {
    const st = String(row.status || "").toUpperCase();
    const isLocked = Boolean(row.locked || st === "LOCKED_USER" || st === "LOCKED_EARLIER" || st === "FINAL");
    if (row.sim_modified) {
      return { cls: "state-sim", pillCls: "sim", pillTxt: row.sim_action === "unlock" ? "SIM UNLOCK" : "SIM LOCK", pillIcon: "" };
    }
    if (isLocked) {
      return { cls: "state-locked", pillCls: "locked-seal", pillTxt: st === "FINAL" ? "FINAL" : "LOCKED", pillIcon: "lock" };
    }
    if (st === "OUT" || row.is_ir) {
      return { cls: "state-out", pillCls: "rose", pillTxt: row.is_ir ? "IR" : "OUT", pillIcon: "" };
    }
    if (flyerSlot) {
      return { cls: "state-flyer", pillCls: "amber", pillTxt: `SWAP ${flyerSlot}`, pillIcon: "" };
    }
    if (st === "PLAYED_OPEN") {
      const rec = String(row.recommendation || "").toUpperCase();
      if (side === "my" && rec.startsWith("LOCK")) {
        return { cls: "state-lock-rec", pillCls: "lock-cta", pillTxt: "LOCK NOW", pillIcon: "cta" };
      }
      if (side === "my" && rec.startsWith("PASS")) {
        return { cls: "state-pass-rec", pillCls: "amber", pillTxt: "PASS", pillIcon: "" };
      }
      return { cls: "state-tonight", pillCls: "cyan", pillTxt: "OPEN", pillIcon: "" };
    }
    if (st === "WEEK_DONE") {
      return { cls: "", pillCls: "", pillTxt: "DONE", pillIcon: "" };
    }
    if (_playsOnDate(row, todayDate)) {
      return { cls: "state-tonight", pillCls: "cyan", pillTxt: "TONIGHT", pillIcon: "" };
    }
    const rg = Number(row.rem_games || 0);
    return { cls: "", pillCls: "", pillTxt: rg > 0 ? `${rg}G LEFT` : "IDLE", pillIcon: "" };
  }

  function _tileSubLine(row, todayDate) {
    const st = String(row.status || "").toUpperCase();
    const cutVal = row.win_opt_cutoff != null ? Number(row.win_opt_cutoff) : (row.ev_cutoff != null ? Number(row.ev_cutoff) : null);
    if (row.locked && row.locked_game_label) {
      return String(row.locked_game_label).replace(/^\d{2}\/\d{2}\s+/, "").replace(/\s*\[Cup\]/i, "");
    }
    if (st === "PLAYED_OPEN" && cutVal != null) {
      return `CUT ${cutVal.toFixed(1)}`;
    }
    if (Array.isArray(row.rem_games_detail) && row.rem_games_detail[0]) {
      const g0 = row.rem_games_detail[0];
      const opp = String(g0.label || "").replace(/^\d{2}\/\d{2}\s+/, "").replace(/\s*\[Cup\]/i, "").trim();
      const tc = getNbaTeamStyle(row.team || "");
      return `${tc.code || ""}${opp ? ` · ${opp}` : ""}`.trim();
    }
    return getNbaTeamStyle(row.team || "").code || "";
  }

  function _renderCourtTileHtml(row, side, isSelected, flyerSlot, todayDate, isBench = false) {
    const pid = String(row.player_id || "");
    const meta = _tileStateMeta(row, side, flyerSlot, todayDate);
    const tc = getNbaTeamStyle(row.team || "");
    const slotDisp = row.locked_slot || row.slot || (row.is_ir ? "IR" : "BN");
    const hasCur = row.current_score != null && Number.isFinite(Number(row.current_score));
    const showCur = hasCur && (row.locked || String(row.status || "").toUpperCase() === "PLAYED_OPEN" || String(row.status || "").toUpperCase() === "WEEK_DONE");
    const valTxt = showCur
      ? Number(row.current_score).toFixed(1)
      : (row.ev_total != null && Number(row.ev_total) > 0 ? Number(row.ev_total).toFixed(1) : "—");
    const isLockedState = meta.cls === "state-locked";
    const isLockRecState = meta.cls === "state-lock-rec";
    const unitTxt = showCur ? (isLockedState ? "BANKED" : "PTS") : (row.ev_total != null && Number(row.ev_total) > 0 ? "EV" : "");
    const isIrRow = Boolean(row.is_ir || String(row.status || "").toUpperCase() === "OUT");

    if (isBench) {
      const portrait = renderPlayerPortrait(pid, row.player_name, row.team, { variant: "bench", eager: false });
      const metaRight = flyerSlot
        ? `<span class="ck-pill amber">SWAP ${escapeHtml(flyerSlot)}</span>`
        : (row.locked ? `<span class="ck-pill locked-seal">${_LOCK_ICON_SVG}LCK</span>` : (Number(row.rem_games || 0) > 0 && !isIrRow ? `<span>· ${Number(row.rem_games)}G</span>` : ""));
      return `
        <button type="button" class="ck-tile is-bench ${meta.cls}${isSelected ? " is-selected" : ""}" data-ck-pid="${escapeHtml(pid)}" data-ck-side="${escapeHtml(side)}" aria-pressed="${isSelected ? "true" : "false"}">
          ${portrait}
          <div class="ck-bench-content">
            <div class="ck-bench-name">${escapeHtml(shortInitialSurname(row.player_name))}</div>
            <div class="ck-bench-bottom">
              <div class="ck-bench-meta"><span>${escapeHtml(tc.code || "")}</span>${metaRight}</div>
              <div class="ck-bench-val-inline">
                <span class="ck-bench-val${isIrRow ? " is-ir" : ""}">${escapeHtml(isIrRow ? "IR" : valTxt)}</span>
                ${!isIrRow && unitTxt ? `<span class="ck-score-unit">${unitTxt}</span>` : ""}
              </div>
            </div>
          </div>
          <span class="ck-team-pip" style="background:${escapeHtml(tc.bg)};" aria-hidden="true"></span>
        </button>`;
    }

    const portrait = renderPlayerPortrait(pid, row.player_name, row.team, { variant: "starter", eager: true });
    const subLine = _tileSubLine(row, todayDate);
    let pillInner = escapeHtml(meta.pillTxt);
    if (meta.pillIcon === "lock") {
      pillInner = `${_LOCK_ICON_SVG}<span>${escapeHtml(meta.pillTxt)}</span>`;
    } else if (meta.pillIcon === "cta") {
      pillInner = `<span class="ck-cta-arrow" aria-hidden="true">↑</span><span>LOCK<span class="ck-cta-now"> NOW</span></span>`;
    }
    return `
      <button type="button" class="ck-tile is-starter ${meta.cls}${isSelected ? " is-selected" : ""}" data-ck-pid="${escapeHtml(pid)}" data-ck-side="${escapeHtml(side)}" aria-pressed="${isSelected ? "true" : "false"}">
        <div class="ck-starter-top">
          <span class="ck-slot-lbl mono">${escapeHtml(slotDisp)}</span>
          <span class="ck-pill ${meta.pillCls}">${pillInner}</span>
        </div>
        <div class="ck-starter-body">
          ${portrait}
          <div class="ck-starter-info">
            <div class="ck-starter-name">${escapeHtml(shortInitialSurname(row.player_name))}</div>
            <div class="ck-starter-sub">${escapeHtml(subLine)}</div>
            <div class="ck-starter-score-row">
              <span class="ck-starter-score${showCur ? "" : " is-ev"}${isLockRecState ? " is-lock-rec" : ""}">${escapeHtml(valTxt)}</span>
              ${unitTxt ? `<span class="ck-score-unit${isLockedState ? " is-banked" : ""}">${unitTxt}</span>` : ""}
            </div>
          </div>
        </div>
        <span class="ck-team-pip" style="background:${escapeHtml(tc.bg)};" aria-hidden="true"></span>
      </button>`;
  }

  function _renderCockpitAnalysisCard(containerEl, data, isSimMode) {
    if (!containerEl) return;
    if (!data || !data.opp) {
      containerEl.innerHTML = `<div class="ck-analysis-card"><div class="ck-bcast-lbl">Bye Week</div><div class="muted" style="font-size:12px;margin-top:4px;">No opponent matchup distribution this week.</div></div>`;
      return;
    }
    const tab = ["traj", "dist", "sims"].includes(state.gdDeskChartTab) ? state.gdDeskChartTab : "traj";
    const lo = data.win_prob_low != null ? Math.round(Number(data.win_prob_low) * 100) : null;
    const hi = data.win_prob_high != null ? Math.round(Number(data.win_prob_high) * 100) : null;
    const sdNow = data.margin_sd != null ? Number(data.margin_sd).toFixed(1) : "—";
    const myLocked = Object.values(state.myLocks || {}).filter(Boolean).length;

    containerEl.innerHTML = `
      <div class="ck-analysis-card">
        <div class="ck-analysis-hdr">
          <div style="display:flex;align-items:center;gap:6px;min-width:0;">
            <span class="ck-bcast-lbl" style="color:var(--text-primary);white-space:nowrap;">Win% Trajectory</span>
            <button type="button" class="ck-expand-link" data-ck-expand-analysis title="Open full Matchup Analytics sheet">Expand ↗</button>
          </div>
          <div class="ck-mini-tabs" role="tablist" aria-label="Compact analysis view">
            <button type="button" class="ck-mini-tab${tab === "traj" ? " active" : ""}" data-ck-ctab="traj" aria-selected="${tab === "traj"}">Trend</button>
            <button type="button" class="ck-mini-tab${tab === "dist" ? " active" : ""}" data-ck-ctab="dist" aria-selected="${tab === "dist"}">Overlap</button>
            <button type="button" class="ck-mini-tab${tab === "sims" ? " active" : ""}" data-ck-ctab="sims" aria-selected="${tab === "sims"}">Sims (${state.simHistory.length})</button>
          </div>
        </div>
        <div class="ck-analysis-plot"></div>
        <div class="ck-analysis-foot">
          <span>Range <b style="color:var(--text-primary);">${lo != null && hi != null ? `${lo}–${hi}%` : "—"}</b></span>
          <span style="color:var(--cyan);font-weight:700;">±${sdNow} SD</span>
          <span style="color:var(--emerald);font-weight:700;">${myLocked}/9 locked</span>
        </div>
      </div>`;

    const plotEl = containerEl.querySelector(".ck-analysis-plot");
    if (tab === "dist") {
      Charts.renderCompactDistSvg(plotEl, data, isSimMode);
    } else if (tab === "sims") {
      if (!state.simHistory.length) {
        plotEl.innerHTML = `<div class="muted" style="font-size:11.5px;padding:18px 6px;text-align:center;">No saved What-If scenarios yet. Switch to What-If mode to compare lock paths.</div>`;
      } else {
        plotEl.innerHTML = state.simHistory.slice(-4).reverse().map((h, i) => {
          const wp = h.win_prob != null ? `${(Number(h.win_prob) * 100).toFixed(1)}%` : "—";
          const sd = h.margin_sd != null ? `±${Number(h.margin_sd).toFixed(1)}` : "";
          return `<div class="ck-sim-row">
            <div style="min-width:0;">
              <div style="font-weight:700;color:${i === 0 ? "var(--cyan)" : "var(--text-primary)"};overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(h.name || "Scenario")}</div>
              <div class="mono muted" style="font-size:10.5px;">${escapeHtml(h.summary || "")}</div>
            </div>
            <div class="mono" style="text-align:right;flex-shrink:0;">
              <div style="font-weight:800;">${wp}</div>
              <div class="muted" style="font-size:10px;">${sd} SD</div>
            </div>
          </div>`;
        }).join("");
      }
    } else {
      Charts.renderCompactTrajectorySvg(plotEl, data, isSimMode);
    }

    containerEl.querySelectorAll("[data-ck-ctab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.gdDeskChartTab = btn.dataset.ckCtab;
        _renderCockpitAnalysisCard(containerEl, data, isSimMode);
      });
    });
    const expBtn = containerEl.querySelector("[data-ck-expand-analysis]");
    if (expBtn) {
      expBtn.addEventListener("click", () => {
        _openMatchupAnalyticsSheet({ kind: "gameday", data });
      });
    }
  }

  function _renderEditorialInspector(containerEl, data, row, side, opts = {}) {
    if (!containerEl || !row) return;
    const isMobileSheet = Boolean(opts.isMobileSheet);
    const onOpenPlan = typeof opts.onOpenPlan === "function" ? opts.onOpenPlan : null;
    const isSimMode = state.lockMode === "simulate";
    const pid = String(row.player_id || "");
    const tc = getNbaTeamStyle(row.team || "");
    const played = Array.isArray(row.played_games) ? row.played_games : [];
    const hasPlayed = played.length > 0;
    const remCount = Number(row.rem_games || (row.rem_games_detail ? row.rem_games_detail.length : 0));
    const st = String(row.status || "").toUpperCase();
    const isLocked = Boolean(row.locked);
    const isAutoLocked = Boolean(row.auto_locked);
    const isOut = st === "OUT" || Boolean(row.is_ir);
    const todayDate = String(data.today_date || _getLocalTodayIso()).slice(0, 10);

    let activePlayedIdx = hasPlayed
      ? (state.gdPickedGameByPid[pid] != null && state.gdPickedGameByPid[pid] < played.length
          ? Number(state.gdPickedGameByPid[pid])
          : played.length - 1)
      : -1;
    let selectedSlot = String(row.locked_slot || row.best_lock_slot || (row.slot !== "BN" && row.slot !== "IR" ? row.slot : ((row.eligible_slots || [])[0] || "UTIL")) || "UTIL");

    const estHypoWin = (val) => {
      const baseWp = data.win_prob != null ? Number(data.win_prob) * 100 : 50;
      const cut = row.win_opt_cutoff != null ? Number(row.win_opt_cutoff) : (row.ev_cutoff != null ? Number(row.ev_cutoff) : (row.ev_total != null ? Number(row.ev_total) : 25));
      const sd = Math.max(10, Number(data.margin_sd || 22));
      return Math.max(1, Math.min(99.5, baseWp + Math.max(-18, Math.min(18, ((val - cut) / sd) * 18))));
    };

    const paint = () => {
      const selGame = (activePlayedIdx >= 0 && played[activePlayedIdx]) ? played[activePlayedIdx] : null;
      const realScore = selGame ? Number(selGame.fpts ?? 0) : (row.current_score != null ? Number(row.current_score) : null);
      const cutVal = row.win_opt_cutoff != null ? Number(row.win_opt_cutoff) : (row.ev_cutoff != null ? Number(row.ev_cutoff) : null);
      const diffVsCut = (realScore != null && cutVal != null) ? (realScore - cutVal) : null;
      const lockWins = diffVsCut != null ? diffVsCut >= 0 : String(row.recommendation || "").toUpperCase().startsWith("LOCK");
      const heroVal = realScore != null
        ? realScore.toFixed(1)
        : (row.ev_total != null && Number(row.ev_total) > 0 ? Number(row.ev_total).toFixed(1) : "—");
      const heroLbl = isLocked
        ? "LOCKED VALUE"
        : (selGame ? `${String(selGame.label || "GAME").toUpperCase()} SCORE` : "WEEKLY EV");
      const heroTone = isLocked ? "is-lock" : (st === "PLAYED_OPEN" ? (lockWins ? "is-lock" : "is-pass") : "");
      const wpNowPct = data.win_prob != null ? Number(data.win_prob) * 100 : 50;
      const wpDelta = row.win_prob_delta_pct != null ? Number(row.win_prob_delta_pct) : null;
      const slotOpts = Array.isArray(row.slot_options) && row.slot_options.length
        ? row.slot_options
        : (row.eligible_slots || []).map((s) => ({ slot: s, available: true, is_best: s === selectedSlot }));
      const totalGames = played.length + (Array.isArray(row.rem_games_detail) ? row.rem_games_detail.length : 0);
      const initScrub = Math.round(realScore != null ? realScore : (row.next_pred != null ? Number(row.next_pred) : 25));

      let splitHtml = "";
      if (st === "PLAYED_OPEN" && realScore != null && side === "my") {
        splitHtml = `
          <div class="ck-decision-split">
            <div class="ck-split-box ${lockWins ? "win" : ""}">
              <div class="ck-bcast-lbl" style="color:${lockWins ? "var(--emerald)" : "var(--text-muted)"};">Lock ${realScore.toFixed(1)}</div>
              <div class="ck-split-val">${wpDelta != null ? `${Math.max(1, Math.min(99.5, wpNowPct + wpDelta)).toFixed(1)}%` : `${wpNowPct.toFixed(1)}%`}${wpDelta != null ? ` <span style="font-size:11px;color:${wpDelta >= 0 ? "var(--emerald)" : "var(--amber)"};">${wpDelta >= 0 ? "+" : ""}${wpDelta.toFixed(1)}%</span>` : ""}</div>
              <div class="ck-split-sub mono">${cutVal != null ? `Cut ${cutVal.toFixed(1)}` : "Exact score"}</div>
            </div>
            <div class="ck-split-box ${!lockWins ? "pass" : ""}">
              <div class="ck-bcast-lbl" style="color:${!lockWins ? "var(--amber)" : "var(--text-muted)"};">Pass · ${remCount}G Left</div>
              <div class="ck-split-val">EV ${(() => { const pev = row.pass_ev != null ? Number(row.pass_ev) : (row.ev_cutoff != null ? Number(row.ev_cutoff) : (row.ev_total != null ? Number(row.ev_total) : null)); return pev != null ? pev.toFixed(1) : "—"; })()}</div>
              <div class="ck-split-sub mono">${row.pass_ev_range ? `P10–90 ${escapeHtml(String(row.pass_ev_range))}` : (row.next_pred != null ? `Next ${Number(row.next_pred).toFixed(1)}` : "")}</div>
            </div>
          </div>`;
      } else if (!isOut) {
        splitHtml = `
          <div class="ck-decision-split">
            <div class="ck-split-box ${isLocked ? "win" : "cyan"}">
              <div class="ck-bcast-lbl" style="color:${isLocked ? "var(--emerald)" : "var(--cyan)"};">${isLocked ? "Locked Slot" : "Slot EV"}</div>
              <div class="ck-split-val">${isLocked && realScore != null ? realScore.toFixed(1) : (row.ev_total != null ? Number(row.ev_total).toFixed(1) : "—")}</div>
              <div class="ck-split-sub mono">${escapeHtml(row.ev_range || `${remCount}G left`)}</div>
            </div>
            <div class="ck-split-box">
              <div class="ck-bcast-lbl">Next Game</div>
              <div class="ck-split-val">${row.next_pred != null ? Number(row.next_pred).toFixed(1) : "—"}</div>
              <div class="ck-split-sub mono">${escapeHtml(row.next_game || "—")}</div>
            </div>
          </div>`;
      }

      const beatRaw = (selGame && selGame.prob_beat_pct != null)
        ? Number(selGame.prob_beat_pct)
        : (row.prob_beat_current_pct != null ? Number(row.prob_beat_current_pct) : null);
      const beatPct = (st === "PLAYED_OPEN" && !isLocked && realScore != null && remCount > 0 && beatRaw != null && Number.isFinite(beatRaw))
        ? Math.max(0, Math.min(100, beatRaw))
        : null;
      const fmtOddsPct = (v) => (v <= 0 ? "0%" : (v < 1 ? "<1%" : (v >= 99.5 ? ">99%" : `${Math.round(v)}%`)));
      let beatCardHtml = "";
      if (beatPct != null) {
        const beatLabel = fmtOddsPct(beatPct);
        const holdLabel = beatPct <= 0 ? "100%" : (beatPct < 1 ? ">99%" : (beatPct >= 99.5 ? "<1%" : `${100 - Math.round(beatPct)}%`));
        const beatTone = beatPct <= 30 ? "safe" : (beatPct < 58 ? "tossup" : "upside");
        const beatTag = beatPct <= 30 ? "Safe Lock" : (beatPct < 58 ? "Coin-Flip Risk" : "Likely Beats");
        beatCardHtml = `
          <div class="ck-beat-card is-${beatTone}">
            <div class="ck-beat-hdr">
              <span class="ck-bcast-lbl">Chance to Beat ${realScore.toFixed(1)}</span>
              <span class="ck-beat-right">
                <span class="ck-beat-tag is-${beatTone}">${beatTag}</span>
                <span class="ck-beat-val">${beatLabel}</span>
              </span>
            </div>
            <progress class="ck-beat-progress is-${beatTone}" max="100" value="${beatPct.toFixed(1)}" aria-label="Chance to beat ${realScore.toFixed(1)} points across ${remCount} remaining games"></progress>
            <div class="ck-beat-sub mono">
              <span>${beatLabel} beat in ${remCount}G left</span>
              <span>${holdLabel} finish lower</span>
            </div>
          </div>`;
      }

      const whyBlock = row.why_html
        ? `<div class="ck-why">${row.why_html}</div>`
        : `<p class="ck-why">${escapeHtml(row.slot_reason || (isOut ? (row.lock_ineligible_reason || "Player is currently inactive / OUT.") : (side === "opp" ? "Toggle opponent lock state to sharpen your matchup Win% uncertainty (±SD)." : `Optimal slot: ${row.slot || "BN"}. ${remCount} game(s) remaining this week.`)))}</p>`;

      let ctaHtml = "";
      if (!isOut) {
        if (isLocked) {
          ctaHtml = `
            <button type="button" class="ck-cta-primary neutral" id="ck-ed-unlock"${IS_STATIC || isAutoLocked ? " disabled" : ""}>${CK_UNLOCK_SVG}<span>${isAutoLocked ? "Auto-Locked" : `Unlock ${escapeHtml(selectedSlot)}`}</span></button>
            <div class="ck-cta-secondary-row">
              <span class="muted" style="font-size:11px;">Locked value sealed for matchup</span>
              <button type="button" class="btn btn-sm btn-ghost" id="ck-ed-sim"${IS_STATIC || isAutoLocked ? " disabled" : ""}>Sim Only</button>
            </div>`;
        } else if (hasPlayed || realScore != null) {
          const canLockNow = !IS_STATIC && !isAutoLocked && (hasPlayed || realScore != null);
          const lblScore = realScore != null ? `${realScore.toFixed(1)} ` : "";
          ctaHtml = `
            <button type="button" class="ck-cta-primary ${lockWins ? "emerald" : "amber"}" id="ck-ed-lock"${!canLockNow ? " disabled" : ""}>${CK_LOCK_SVG}<span>${isSimMode ? `Stage ${lblScore}at ${escapeHtml(selectedSlot)}` : `Lock ${lblScore}at ${escapeHtml(selectedSlot)}`}</span></button>
            <div class="ck-cta-secondary-row">
              <span class="muted" style="font-size:11px;">${isSimMode ? "Sandbox preview (not saved)" : "Stages lock until you Save"}</span>
              <button type="button" class="btn btn-sm btn-ghost" id="ck-ed-sim"${!canLockNow ? " disabled" : ""}>Sim Only</button>
            </div>`;
        } else {
          ctaHtml = `
            <button type="button" class="ck-cta-primary cyan" id="ck-ed-plan">Open Daily Lineup Plan →</button>`;
        }
      } else if (isMobileSheet) {
        ctaHtml = `<button type="button" class="ck-cta-primary neutral" id="ck-ed-close-ok">Close</button>`;
      }

      const posTxt = Array.isArray(row.positions) && row.positions.length ? row.positions.join("/") : (row.slot || "");
      const nm = splitHeroName(row.player_name);
      const metaParts = [
        tc.code || "",
        posTxt,
        row.injury && row.injury !== "Healthy" ? row.injury : "",
        row.next_min != null ? `${Number(row.next_min).toFixed(1)} MIN` : "",
        row.vegas_total != null ? `O/U ${Number(row.vegas_total).toFixed(1)}` : "",
        row.next_play_prob_pct != null ? `PLAY ${Number(row.next_play_prob_pct).toFixed(0)}%` : "",
      ].filter(Boolean);
      const metaStripHtml = metaParts.map((part, i) => `${i > 0 ? '<span class="sep">|</span>' : ""}<span>${escapeHtml(part)}</span>`).join("");
      const stairSvg = Charts.buildStaircaseSvg(row, activePlayedIdx, todayDate);

      containerEl.innerHTML = `
        <div class="ck-editorial-card">
          <div class="ck-hero-band" style="background:linear-gradient(135deg, ${_hexToRgba(tc.bg, 0.44)} 0%, #131D28 74%);">
            <div class="ck-hero-top-stripe" style="background:${escapeHtml(tc.bg)};"></div>
            <div class="ck-hero-row">
              <div class="ck-hero-id">
                ${renderPlayerPortrait(pid, row.player_name, row.team, { variant: "hero", eager: true })}
                <div class="ck-hero-name-wrap">
                  ${nm.first ? `<div class="ck-hero-first">${escapeHtml(nm.first)}</div>` : ""}
                  <div class="ck-hero-last" ${isMobileSheet ? 'id="ck-sheet-title"' : ""}>${escapeHtml(nm.last || row.player_name)}</div>
                  <div class="ck-hero-meta mono">${escapeHtml(tc.code || "")}${side === "opp" ? " · OPP" : (row.slot ? ` · ${escapeHtml(row.slot)}` : "")}</div>
                </div>
              </div>
              <div class="ck-hero-score-wrap">
                <div class="ck-hero-score ${heroTone}">${escapeHtml(heroVal)}</div>
                <div class="ck-hero-score-lbl">${escapeHtml(heroLbl)}</div>
              </div>
            </div>
            ${isMobileSheet ? `<button type="button" class="ck-sheet-close" id="ck-sheet-x" aria-label="Close player card"><svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M18 6L6 18M6 6l12 12"/></svg></button>` : ""}
          </div>
          ${metaStripHtml ? `<div class="ck-hero-meta-strip">${metaStripHtml}</div>` : ""}
          <div class="ck-ed-body">
            ${stairSvg ? `
              <div>
                <div class="ck-stair-hdr">
                  <span class="ck-bcast-lbl">${isLocked ? `Week Schedule (${totalGames}G)` : `Cutoff Staircase (${totalGames}G)`}</span>
                  <span class="ck-stair-hint${!isLocked && played.length > 1 ? " is-interactive" : ""}">${isLocked ? (remCount > 0 ? "Banked · rest skipped" : "Banked · week done") : (played.length > 1 ? "Click played bar to switch" : "Steps down to FINAL")}</span>
                </div>
                ${stairSvg}
              </div>` : ""}
            ${!isOut && slotOpts.length > 1 ? `
              <div class="ck-slot-chips" role="group" aria-label="Choose target lineup slot">
                ${(() => {
                  const holisticSlot = String(row.best_lock_slot || selectedSlot || "");
                  return slotOpts.map((o) => {
                    const sName = String(o.slot || o);
                    const avail = o.available !== false;
                    const on = sName === selectedSlot;
                    const isHolistic = sName === holisticSlot;
                    const isGreedyOther = Boolean(o.is_best) && !isHolistic;
                    const chipTitle = isHolistic
                      ? " title=\"Best holistic team plan slot\""
                      : (isGreedyOther ? " title=\"Single-slot greedy max Win%\"" : "");
                    const wpTxt = o.flex_win_prob != null ? ` ${(Number(o.flex_win_prob) * 100).toFixed(1)}%` : "";
                    return `<button type="button" class="ck-slot-chip${on ? " active" : ""}${!avail ? " unavail" : ""}" data-ck-slot="${escapeHtml(sName)}"${chipTitle}${!avail ? " disabled" : ""}>${isHolistic ? "★ " : ""}${escapeHtml(sName)}${wpTxt}</button>`;
                  }).join("");
                })()}
              </div>` : ""}
            ${ctaHtml}
            ${splitHtml}
            ${beatCardHtml}
            ${whyBlock}
            ${!isOut ? `
              <details class="ck-details">
                <summary>What-If Score Test &amp; Matchup Stats</summary>
                <div class="ck-details-body">
                  <div class="ck-stat-pills">
                    ${row.ev_cutoff != null ? `<span class="ck-stat-pill">EV Cut <b>${Number(row.ev_cutoff).toFixed(1)}</b></span>` : ""}
                    ${row.next_min != null ? `<span class="ck-stat-pill">Min <b>${Number(row.next_min).toFixed(1)}</b></span>` : ""}
                    ${row.vegas_total != null ? `<span class="ck-stat-pill">O/U <b>${Number(row.vegas_total).toFixed(1)}</b></span>` : ""}
                    ${row.next_play_prob_pct != null ? `<span class="ck-stat-pill">Play <b>${Number(row.next_play_prob_pct).toFixed(0)}%</b></span>` : ""}
                    ${row.avail_rate_pct != null ? `<span class="ck-stat-pill">Dur <b>${Number(row.avail_rate_pct).toFixed(0)}%</b></span>` : ""}
                  </div>
                  <div style="display:flex;justify-content:space-between;font-size:11.5px;">
                    <span class="muted">Hypothetical score preview</span>
                    <span class="mono" id="ck-hypo-out" style="color:var(--cyan);font-weight:700;">${initScrub} pts → ${estHypoWin(initScrub).toFixed(1)}%</span>
                  </div>
                  <input id="ck-hypo-range" type="range" min="5" max="65" step="0.5" value="${initScrub}" class="ck-whatif-range" aria-label="Hypothetical player score" />
                </div>
              </details>` : ""}
          </div>
        </div>`;

      const xBtn = containerEl.querySelector("#ck-sheet-x");
      if (xBtn) xBtn.addEventListener("click", _closePlayerSheet);
      const okBtn = containerEl.querySelector("#ck-ed-close-ok");
      if (okBtn) okBtn.addEventListener("click", _closePlayerSheet);
      const planBtn = containerEl.querySelector("#ck-ed-plan");
      if (planBtn) {
        planBtn.addEventListener("click", () => {
          if (isMobileSheet) _closePlayerSheet();
          if (onOpenPlan) onOpenPlan();
        });
      }
      containerEl.querySelectorAll("[data-pick-game]").forEach((el) => {
        const pick = () => {
          activePlayedIdx = Number(el.dataset.pickGame);
          state.gdPickedGameByPid[pid] = activePlayedIdx;
          paint();
        };
        el.addEventListener("click", pick);
        el.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); }
        });
      });
      containerEl.querySelectorAll("[data-ck-slot]").forEach((btn) => {
        btn.addEventListener("click", () => {
          selectedSlot = btn.dataset.ckSlot;
          paint();
        });
      });
      const slider = containerEl.querySelector("#ck-hypo-range");
      const out = containerEl.querySelector("#ck-hypo-out");
      if (slider && out) {
        slider.addEventListener("input", () => {
          const v = Number(slider.value);
          out.textContent = `${v.toFixed(1)} pts → ${estHypoWin(v).toFixed(1)}%`;
        });
      }
      const lockBtn = containerEl.querySelector("#ck-ed-lock");
      if (lockBtn) {
        lockBtn.addEventListener("click", () => {
          const gamePatch = selGame
            ? { score: Number(selGame.fpts), game_label: String(selGame.label || "Game"), lock_game_value: `${Number(selGame.fpts).toFixed(1)}|${String(selGame.label || "Game")}` }
            : null;
          stageCardLockEdit(side, pid, selectedSlot, state.lockMode === "simulate", gamePatch);
          if (isMobileSheet) _closePlayerSheet();
        });
      }
      const simBtn = containerEl.querySelector("#ck-ed-sim");
      if (simBtn) {
        simBtn.addEventListener("click", () => {
          const gamePatch = selGame
            ? { score: Number(selGame.fpts), game_label: String(selGame.label || "Game"), lock_game_value: `${Number(selGame.fpts).toFixed(1)}|${String(selGame.label || "Game")}` }
            : null;
          const hadDiffs = Boolean(state.lockMode === "simulate" && state.simDraft && draftHasDiffs(state.simDraft, state.simAppliedDraft || state.savedLockState));
          if (isLocked) stageCardUnlockEdit(side, pid, true);
          else stageCardLockEdit(side, pid, selectedSlot, true, gamePatch);
          if (isMobileSheet) _closePlayerSheet();
          if (!IS_STATIC && !state.simBusy && !hadDiffs) runPendingSimulation();
        });
      }
      const unlockBtn = containerEl.querySelector("#ck-ed-unlock");
      if (unlockBtn) {
        unlockBtn.addEventListener("click", () => {
          stageCardUnlockEdit(side, pid, state.lockMode === "simulate");
          if (isMobileSheet) _closePlayerSheet();
        });
      }
    };
    paint();
  }

  function _openPlayerSheet(data, row, side, onOpenPlan) {
    _wireSheetDialog("player-inspector-dialog");
    const dlg = document.getElementById("player-inspector-dialog");
    const body = document.getElementById("player-inspector-sheet-body");
    if (!dlg || !body || !row) return;
    _resetSheetDragStyles(dlg);
    dlg.scrollTop = 0;
    _renderEditorialInspector(body, data, row, side, { isMobileSheet: true, onOpenPlan });
    if (!dlg.open) {
      if (typeof dlg.showModal === "function") dlg.showModal();
      else dlg.setAttribute("open", "");
    }
  }

  const SHEET_CLOSE_SVG = '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M18 6L6 18M6 6l12 12"/></svg>';

  function _openWaiverSheet(row, waiverData) {
    _wireSheetDialog("player-inspector-dialog");
    const dlg = document.getElementById("player-inspector-dialog");
    const body = document.getElementById("player-inspector-sheet-body");
    if (!dlg || !body || !row) return;
    _resetSheetDragStyles(dlg);
    dlg.scrollTop = 0;
    const tc = getNbaTeamStyle(row.team || "");
    const dropTarget = (row.replaces && row.replaces !== "Bench Stash Only") ? row.replaces : (row.ros_replaces || "Weakest Roster Spot");
    const wpGain = row.win_pct_gain_pct != null ? Number(row.win_pct_gain_pct) : null;
    const evGain = row.ev_gain != null ? Number(row.ev_gain) : null;
    const gainTxt = wpGain != null ? `${wpGain >= 0 ? "+" : ""}${wpGain.toFixed(2)}% Win%` : (evGain != null ? `${evGain >= 0 ? "+" : ""}${evGain.toFixed(1)} EV` : "—");
    const gainCls = (wpGain != null ? wpGain : (evGain || 0)) >= 0 ? "kpi-pos" : "kpi-neg";
    const tagCls = row.role_tag === "Sticky Breakout" ? "badge-emerald" : ((row.role_tag === "Youth Upside" || row.role_tag === "Durable Core") ? "badge-cyan" : (row.role_tag === "Fragile / Risk" ? "badge-rose" : "badge-amber"));

    body.innerHTML = `
      <div class="ck-editorial-card">
        <div class="ck-hero-band" style="--team-tint:${escapeHtml(tc.bg || "#0C3B54")};">
          <button type="button" class="icon-btn ck-sheet-close" data-close-player-sheet aria-label="Close player sheet">${SHEET_CLOSE_SVG}</button>
          <div class="ck-hero-main">
            <div class="ck-hero-portrait">${renderPlayerPortrait(row.player_id, row.player_name, row.team, { size: 78 })}</div>
            <div class="ck-hero-info">
              <div class="ck-hero-eyebrow">
                <span class="badge badge-cyan">WAIVER TARGET</span>
                ${row.role_tag ? `<span class="badge ${tagCls}">${escapeHtml(row.role_tag)}</span>` : ""}
              </div>
              <h2 id="ck-sheet-title" class="ck-hero-name">${escapeHtml(row.player_name)}</h2>
              <div class="ck-hero-meta">${renderTeamLogoBadge(row.team, "nba-logo-xs")} <span>${escapeHtml(row.positions || "FLEX")}</span>${row.injury_status ? ` · <span class="badge badge-amber st-badge-xs">${escapeHtml(row.injury_status)}</span>` : ""}</div>
            </div>
          </div>
        </div>
        <div class="ck-sheet-section">
          <div class="waiver-sheet-swap">
            <span class="wp-add-lbl">ADD</span> <b>${escapeHtml(row.player_name)}</b>
            <span class="muted">→</span>
            <span class="wp-drop-lbl">DROP</span> <b>${escapeHtml(dropTarget)}</b>
            <span class="mono ${gainCls}" style="margin-left:auto;font-weight:800;">${escapeHtml(gainTxt)}</span>
          </div>
          <div class="sheet-kpi-4">
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">Rem EV (${row.rem_games ?? 0}G)</div><div class="sheet-kpi-val mono kpi-cyan">${Number(row.rem_week_ev || 0).toFixed(1)}</div></div>
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">Next Wk (${row.next_week_games ?? "—"}G)</div><div class="sheet-kpi-val mono">${Number(row.next_week_ev || 0).toFixed(1)}</div></div>
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">ROS / wk</div><div class="sheet-kpi-val mono">${Number(row.ros_weekly_ev || 0).toFixed(1)}</div></div>
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">Playoffs / wk</div><div class="sheet-kpi-val mono kpi-pos">${Number(row.playoff_weekly_ev || 0).toFixed(1)}</div></div>
          </div>
          <div class="sheet-kpi-4" style="margin-top:8px;">
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">ROS Health</div><div class="sheet-kpi-val mono">${row.ros_health_pct ?? "—"}%</div></div>
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">Durability</div><div class="sheet-kpi-val mono">${row.avail_rate_pct ?? "—"}%</div></div>
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">Stickiness</div><div class="sheet-kpi-val mono">${row.stickiness_pct ?? "—"}%</div></div>
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">Upside</div><div class="sheet-kpi-val mono">${row.breakout_score != null ? Number(row.breakout_score).toFixed(0) : "—"}</div></div>
          </div>
          ${row.role_reason ? `<div class="ck-why-box" style="margin-top:10px;"><b>Profile Drivers:</b> ${escapeHtml(row.role_reason)}</div>` : ""}
          ${(row.tags || row.schedule) ? `<div class="ck-why-box" style="margin-top:8px;">${row.tags ? `<div><b>Context:</b> ${escapeHtml(row.tags)}</div>` : ""}${row.schedule ? `<div class="muted mono" style="margin-top:4px;font-size:11.5px;">${escapeHtml(row.schedule)}</div>` : ""}</div>` : ""}
          <div class="dossier-actions" style="margin-top:14px;">
            <button type="button" class="btn btn-sm btn-ghost" data-close-player-sheet>Close</button>
            <button type="button" class="btn btn-sm btn-primary" data-waiver-open-ros>View in ROS Board →</button>
          </div>
        </div>
      </div>`;

    body.querySelectorAll("[data-close-player-sheet]").forEach((btn) => btn.addEventListener("click", () => _closeSheetDialog("player-inspector-dialog")));
    const rosBtn = body.querySelector("[data-waiver-open-ros]");
    if (rosBtn) {
      rosBtn.addEventListener("click", () => {
        _closeSheetDialog("player-inspector-dialog");
        switchTab("ros");
      });
    }
    if (!dlg.open) {
      if (typeof dlg.showModal === "function") dlg.showModal();
      else dlg.setAttribute("open", "");
    }
  }

  function _openRivalSheet(row, owner, onAddToTrade) {
    _wireSheetDialog("player-inspector-dialog");
    const dlg = document.getElementById("player-inspector-dialog");
    const body = document.getElementById("player-inspector-sheet-body");
    if (!dlg || !body || !row) return;
    _resetSheetDragStyles(dlg);
    dlg.scrollTop = 0;
    const tc = getNbaTeamStyle(row.team || "");
    const isRival = Boolean(owner && owner !== state.user && owner !== "Waivers");
    const dragVal = Number(row.injury_discount_ev || 0);

    body.innerHTML = `
      <div class="ck-editorial-card">
        <div class="ck-hero-band" style="--team-tint:${escapeHtml(tc.bg || "#1A2635")};">
          <button type="button" class="icon-btn ck-sheet-close" data-close-player-sheet aria-label="Close player sheet">${SHEET_CLOSE_SVG}</button>
          <div class="ck-hero-main">
            <div class="ck-hero-portrait">${renderPlayerPortrait(row.player_id, row.player_name, row.team, { size: 78 })}</div>
            <div class="ck-hero-info">
              <div class="ck-hero-eyebrow">
                <span class="badge ${isRival ? "badge-amber" : "badge-slate"}">${escapeHtml(owner || "Waivers")}</span>
                ${row.role_tag ? `<span class="badge badge-cyan">${escapeHtml(row.role_tag)}</span>` : ""}
              </div>
              <h2 id="ck-sheet-title" class="ck-hero-name">${escapeHtml(row.player_name)}</h2>
              <div class="ck-hero-meta">${renderTeamLogoBadge(row.team, "nba-logo-xs")} <span>Age ${row.player_age != null ? Number(row.player_age).toFixed(1) : "—"}</span>${row.injury_status ? ` · <span class="badge badge-rose st-badge-xs">${escapeHtml(row.injury_status)}</span>` : ""}</div>
            </div>
          </div>
        </div>
        <div class="ck-sheet-section">
          <div class="sheet-kpi-4">
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">Adj ROS / wk</div><div class="sheet-kpi-val mono kpi-cyan">${Number(row.weekly_lockin_ev || 0).toFixed(1)}</div></div>
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">Healthy / wk</div><div class="sheet-kpi-val mono">${Number(row.healthy_weekly_ev || 0).toFixed(1)}</div></div>
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">Playoffs / wk</div><div class="sheet-kpi-val mono kpi-pos">${Number(row.playoff_weekly_ev || 0).toFixed(1)}</div></div>
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">ROS Health</div><div class="sheet-kpi-val mono">${row.ros_health_pct ?? "—"}%</div></div>
          </div>
          <div class="sheet-kpi-4" style="margin-top:8px;">
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">Injury Drag</div><div class="sheet-kpi-val mono ${dragVal < -0.5 ? "kpi-neg" : ""}">${dragVal >= 0 ? "+" : ""}${dragVal.toFixed(1)}</div></div>
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">PO Games</div><div class="sheet-kpi-val mono">${row.playoff_games ?? "—"}G</div></div>
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">Stickiness</div><div class="sheet-kpi-val mono">${row.stickiness_pct ?? "—"}%</div></div>
            <div class="sheet-kpi"><div class="sheet-kpi-lbl">Upside</div><div class="sheet-kpi-val mono">${row.breakout_score != null ? Number(row.breakout_score).toFixed(0) : "—"}</div></div>
          </div>
          ${row.role_reason ? `<div class="ck-why-box" style="margin-top:10px;"><b>Profile Drivers:</b> ${escapeHtml(row.role_reason)}</div>` : ""}
          <div class="dossier-actions" style="margin-top:14px;">
            ${isRival ? `<button type="button" class="btn btn-sm btn-ghost" data-rival-open-dossier>Open ${escapeHtml(owner)} Dossier →</button>` : `<button type="button" class="btn btn-sm btn-ghost" data-close-player-sheet>Close</button>`}
            ${typeof onAddToTrade === "function" ? `<button type="button" class="btn btn-sm btn-primary" data-rival-add-trade>Add to Trade Lab →</button>` : ""}
          </div>
        </div>
      </div>`;

    body.querySelectorAll("[data-close-player-sheet]").forEach((btn) => btn.addEventListener("click", () => _closeSheetDialog("player-inspector-dialog")));
    const trBtn = body.querySelector("[data-rival-add-trade]");
    if (trBtn && typeof onAddToTrade === "function") {
      trBtn.addEventListener("click", () => {
        _closeSheetDialog("player-inspector-dialog");
        onAddToTrade();
      });
    }
    const dosBtn = body.querySelector("[data-rival-open-dossier]");
    if (dosBtn && isRival) {
      dosBtn.addEventListener("click", () => {
        _closeSheetDialog("player-inspector-dialog");
        _openManagerDossierSheet(owner);
      });
    }
    if (!dlg.open) {
      if (typeof dlg.showModal === "function") dlg.showModal();
      else dlg.setAttribute("open", "");
    }
  }

  function _openMatchupAnalyticsSheet(payload) {
    _wireSheetDialog("matchup-analytics-dialog");
    const dlg = document.getElementById("matchup-analytics-dialog");
    const body = document.getElementById("matchup-analytics-sheet-body");
    if (!dlg || !body || !payload) return;
    _resetSheetDragStyles(dlg);
    dlg.scrollTop = 0;

    const isLeague = payload.kind === "league";
    const allMatchups = isLeague && Array.isArray(payload.allMatchups) ? payload.allMatchups : [];
    const teamsMap = (isLeague && payload.teamsMap) || {};
    let curIdx = isLeague ? Number(payload.activeIdx || 0) : 0;

    const paint = () => {
      const m = isLeague ? (allMatchups[curIdx] || payload.matchup) : null;
      const gd = !isLeague ? payload.data : null;
      if (!isLeague && (!gd || !gd.opp)) {
        body.innerHTML = `<div class="ck-sheet-hdr"><h2 id="ma-sheet-title" class="ck-sheet-title">Matchup Analytics</h2><button type="button" class="icon-btn" data-close-ma-sheet aria-label="Close">${SHEET_CLOSE_SVG}</button></div><div class="ck-sheet-section muted">Bye week — no opponent distribution available.</div>`;
        body.querySelector("[data-close-ma-sheet]")?.addEventListener("click", () => _closeSheetDialog("matchup-analytics-dialog"));
        return;
      }

      const week = isLeague ? payload.week : gd.week;
      const nameA = isLeague ? m.team_a.display_name : gd.my.display_name;
      const nameB = isLeague ? m.team_b.display_name : gd.opp.display_name;
      const wp = isLeague ? m.win_prob_a : gd.win_prob;
      const wpLo = isLeague ? m.win_prob_low_a : gd.win_prob_low;
      const wpHi = isLeague ? m.win_prob_high_a : gd.win_prob_high;
      const mSd = isLeague ? m.margin_sd : gd.margin_sd;
      const traj = isLeague ? m.win_trajectory : gd.win_trajectory;
      const isSim = Boolean(!isLeague && gd.is_simulated);

      const switcherHtml = allMatchups.length > 1
        ? `<select id="ma-matchup-sel" class="st-preset-select" aria-label="Switch matchup" style="max-width:260px;">
            ${allMatchups.map((x, i) => `<option value="${i}"${i === curIdx ? " selected" : ""}>${x.is_my_matchup ? "★ " : ""}${escapeHtml(x.team_a.display_name)} vs ${escapeHtml(x.team_b.display_name)} (${(Number(x.win_prob_a || 0.5) * 100).toFixed(0)}%)</option>`).join("")}
          </select>`
        : "";

      body.innerHTML = `
        <div class="ck-sheet-hdr">
          <div style="min-width:0;">
            <h2 id="ma-sheet-title" class="ck-sheet-title">${escapeHtml(nameA)} vs ${escapeHtml(nameB)}</h2>
            <div class="muted" style="font-size:12px;">Week ${week || ""} · Correlated Lock-In Simulation${isSim ? " (What-If Active)" : ""}</div>
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex-shrink:0;">
            ${switcherHtml}
            <button type="button" class="icon-btn" data-close-ma-sheet aria-label="Close matchup analytics">${SHEET_CLOSE_SVG}</button>
          </div>
        </div>
        <div class="ck-sheet-section">
          <div class="ma-top-grid">
            <div class="glass-card gauge-card" id="ma-gauge"></div>
            <div class="chart-card" style="margin:0;"><div id="ma-dist-chart" class="chart-box"></div></div>
          </div>
          ${traj && Array.isArray(traj.points) && traj.points.length ? `
            <div class="chart-card" style="margin-top:12px;margin-bottom:0;">
              <div id="ma-traj-chart" class="chart-box"></div>
              <div id="ma-traj-breakdown" style="margin-top:8px;"></div>
            </div>` : ""}
          ${!isLeague && Array.isArray(gd.lineup) && gd.lineup.length ? `
            <details class="ck-details" style="margin-top:12px;">
              <summary>Optimal Starting Lineup (${gd.lineup.length})</summary>
              <div class="ck-details-body" id="ma-lineup-table" style="padding-top:8px;"></div>
            </details>` : ""}
        </div>`;

      body.querySelector("[data-close-ma-sheet]")?.addEventListener("click", () => _closeSheetDialog("matchup-analytics-dialog"));
      const selEl = body.querySelector("#ma-matchup-sel");
      if (selEl) {
        selEl.addEventListener("change", () => {
          curIdx = Number(selEl.value) || 0;
          paint();
        });
      }

      if (!dlg.open) {
        if (typeof dlg.showModal === "function") dlg.showModal();
        else dlg.setAttribute("open", "");
      }

      // Render charts AFTER dialog is open so clientWidth is measured accurately
      requestAnimationFrame(() => {
        Charts.renderWinGauge("#ma-gauge", wp, wpLo, wpHi, mSd, isSim ? "Simulated Win Odds" : "Matchup Win Odds & Uncertainty");
        if (isLeague) {
          const ta = teamsMap[String(m.team_a.roster_id)] || m.team_a;
          const tb = teamsMap[String(m.team_b.roster_id)] || m.team_b;
          if (ta && tb && Array.isArray(ta.draws_sample) && Array.isArray(tb.draws_sample)) {
            Charts.plotMultiTeamDist("ma-dist-chart", [ta, tb]);
          } else {
            const dEl = document.getElementById("ma-dist-chart");
            if (dEl) dEl.innerHTML = `<div class="muted" style="padding:20px;text-align:center;">Distribution samples unavailable for this pairing.</div>`;
          }
        } else {
          Charts.plotMatchupDist("ma-dist-chart", gd, buildOverlayScenariosList(gd));
        }
        if (traj && Array.isArray(traj.points) && traj.points.length) {
          Charts.plotWinTrajectory("ma-traj-chart", traj);
          renderTrajectoryBreakdown("ma-traj-breakdown", traj);
        }
        if (!isLeague && Array.isArray(gd.lineup) && gd.lineup.length) {
          renderTable({
            container: "#ma-lineup-table",
            rows: gd.lineup,
            searchable: false,
            columns: [
              { key: "slot", label: "Slot", type: "badge", help: "Assigned optimal weekly lineup slot" },
              { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true, help: "Player full name & NBA team" },
              { key: "injury", label: "Injury", type: "badge", help: "Current Sleeper availability designation" },
              { key: "status", label: "Status", type: "badge", help: "Slot state" },
              { key: "sleeper_score", label: "Sleeper Pts", type: "num", decimals: 1, grad: "seq", help: "Logged or locked points" },
              { key: "ev_total", label: "Slot EV", type: "num", decimals: 1, grad: "seq", help: "Expected weekly FPTS" },
              { key: "rem_games", label: "Rem G", type: "rank", grad: "seq", help: "Remaining NBA games" },
            ],
          });
        }
      });
    };

    paint();
  }

  function _openManagerDossierSheet(managerName) {
    const cleanMgr = String(managerName || "").trim();
    if (!cleanMgr) return;
    _wireSheetDialog("manager-dossier-dialog");
    const dlg = document.getElementById("manager-dossier-dialog");
    const body = document.getElementById("manager-dossier-sheet-body");
    if (!dlg || !body) return;
    _resetSheetDragStyles(dlg);
    dlg.scrollTop = 0;
    dlg.dataset.activeManager = cleanMgr;

    const rKey = `rankings:${state.leagueId}:${state.week}:${state.rankingsHealthy}`;
    const hKey = `history:${state.leagueId}:${state.histSeason}:${state.histPlayoffs}`;
    const dKey = `draft:${state.leagueId}`;

    const failedKeys = new Set();

    const paint = () => {
      if (dlg.dataset.activeManager !== cleanMgr) return;
      const rData = state.cache[rKey];
      const hData = state.cache[hKey];
      const dData = state.cache[dKey];
      const bootTeam = (state.bootstrap?.teams || []).find((t) => t.display_name === cleanMgr);
      const rRow = (rData?.rows || []).find((r) => r.team === cleanMgr);
      const hRow = (hData?.summary || []).find((r) => r.manager === cleanMgr);
      const dRow = (dData?.team_grades || []).find((g) => g.manager === cleanMgr);
      const isMe = cleanMgr === state.user;
      const recTxt = (rRow && rRow.record) || (hRow && hRow.h2h_record) || (bootTeam ? `${bootTeam.wins}-${bootTeam.losses}` : "");

      const powerHtml = rRow
        ? `<div class="dossier-big mono kpi-cyan">#${rRow.power_rank}</div>
           <div class="dossier-line">Title <b>${Number(rRow.champ_pct).toFixed(1)}%</b> · PO <b>${Number(rRow.playoff_pct).toFixed(0)}%</b> · Bye <b>${Number(rRow.bye_pct).toFixed(0)}%</b></div>
           <div class="dossier-sub mono">Wk EV ${Number(rRow.true_weekly_ev).toFixed(1)} · PO EV ${Number(rRow.playoff_weekly_ev).toFixed(1)}</div>`
        : `<div class="muted" style="font-size:12px;">${rData ? "No rankings entry." : (failedKeys.has(rKey) ? "Unavailable right now." : "Loading rankings...")}</div>`;

      const apHtml = hRow
        ? `<div class="dossier-big mono">#${hRow.allplay_rank} <span style="font-size:14px;color:var(--text-secondary);">(${Number(hRow.allplay_win_pct).toFixed(1)}%)</span></div>
           <div class="dossier-line">Luck <b class="${Number(hRow.schedule_luck_wins) >= 0 ? "kpi-pos" : "kpi-neg"}">${Number(hRow.schedule_luck_wins) >= 0 ? "+" : ""}${Number(hRow.schedule_luck_wins).toFixed(2)} W</b> · Exp ${Number(hRow.expected_h2h_wins).toFixed(1)} W</div>
           <div class="dossier-sub mono">Avg ${Number(hRow.avg_fpts).toFixed(1)} ± ${Number(hRow.std_fpts).toFixed(1)}</div>`
        : `<div class="muted" style="font-size:12px;">${hData ? "No history entry." : (failedKeys.has(hKey) ? "Unavailable right now." : "Loading history...")}</div>`;

      const skillHtml = hRow && hRow.lockin_skill_pct != null
        ? `<div class="dossier-big mono kpi-pos">${escapeHtml(hRow.lockin_grade || "—")} <span style="font-size:14px;color:var(--text-secondary);">(${Number(hRow.lockin_skill_pct).toFixed(1)}%)</span></div>
           <div class="dossier-line">Oracle Cap <b>${Number(hRow.oracle_capture_pct || 0).toFixed(1)}%</b></div>
           <div class="dossier-sub mono">Left ${Number(hRow.pts_left_per_wk || 0).toFixed(1)} pts/wk · Perf ${Number(hRow.perfect_lock_pct || 0).toFixed(0)}%</div>`
        : (hRow
          ? `<div class="dossier-big mono">${Number(hRow.lineup_eff_pct || 0).toFixed(1)}%</div><div class="dossier-sub">Lineup efficiency</div>`
          : `<div class="muted" style="font-size:12px;">${hData ? "No boxscore logs." : (failedKeys.has(hKey) ? "Unavailable right now." : "Loading skill data...")}</div>`);

      const draftHtml = dRow
        ? `<div class="dossier-big mono kpi-cyan">${escapeHtml(dRow.grade || "—")} <span style="font-size:14px;color:var(--text-secondary);">(#${dRow.draft_rank})</span></div>
           <div class="dossier-line">WAR <b>${Number(dRow.combined_surplus_fpts) >= 0 ? "+" : ""}${Number(dRow.combined_surplus_fpts).toFixed(1)}</b> · Hlth <b>${escapeHtml(dRow.healthy_grade || "—")}</b></div>
           <div class="dossier-sub" title="${escapeHtml(dRow.best_steal || "")}">Best: ${escapeHtml((dRow.best_steal || "—").split(" (")[0])}</div>`
        : `<div class="muted" style="font-size:12px;">${dData ? "No draft record." : (failedKeys.has(dKey) ? "Unavailable right now." : "Loading draft grades...")}</div>`;

      body.innerHTML = `
        <div class="ck-sheet-hdr">
          <div style="min-width:0;">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <h2 id="md-sheet-title" class="ck-sheet-title">${escapeHtml(cleanMgr)}</h2>
              ${recTxt ? `<span class="badge badge-slate mono">${escapeHtml(recTxt)}</span>` : ""}
              ${isMe ? `<span class="badge badge-cyan">YOU</span>` : ""}
            </div>
            <div class="muted" style="font-size:12px;">Manager Dossier · Power, Luck, Skill &amp; Draft</div>
          </div>
          <button type="button" class="icon-btn" data-close-md-sheet aria-label="Close manager dossier">${SHEET_CLOSE_SVG}</button>
        </div>
        <div class="ck-sheet-section">
          <div class="dossier-grid">
            <div class="dossier-card"><div class="dossier-lbl">Power &amp; Playoff Odds</div>${powerHtml}</div>
            <div class="dossier-card"><div class="dossier-lbl">All-Play &amp; Luck</div>${apHtml}</div>
            <div class="dossier-card"><div class="dossier-lbl">Lock-In Skill</div>${skillHtml}</div>
            <div class="dossier-card"><div class="dossier-lbl">Draft Grade</div>${draftHtml}</div>
          </div>
          <div class="dossier-actions" style="margin-top:14px;">
            ${isMe
              ? `<button type="button" class="btn btn-sm btn-ghost" data-close-md-sheet>Close</button><button type="button" class="btn btn-sm btn-primary" data-md-goto-gd>Go to My Game-Day →</button>`
              : `<button type="button" class="btn btn-sm btn-ghost" data-md-scout>Scout Roster →</button><button type="button" class="btn btn-sm btn-primary" data-md-trade>Build Trade with ${escapeHtml(cleanMgr)} →</button>`}
          </div>
        </div>`;

      body.querySelectorAll("[data-close-md-sheet]").forEach((btn) => btn.addEventListener("click", () => _closeSheetDialog("manager-dossier-dialog")));
      body.querySelector("[data-md-goto-gd]")?.addEventListener("click", () => {
        _closeSheetDialog("manager-dossier-dialog");
        switchTab("gameday");
      });
      body.querySelector("[data-md-trade]")?.addEventListener("click", () => {
        state.tradePartner = cleanMgr;
        state.tradeGiveB.clear();
        state.tradeMobileSide = "partner";
        _closeSheetDialog("manager-dossier-dialog");
        switchTab("trade");
      });
      body.querySelector("[data-md-scout]")?.addEventListener("click", () => {
        _closeSheetDialog("manager-dossier-dialog");
        const sel = document.getElementById("user-select");
        if (sel && [...sel.options].some((o) => o.value === cleanMgr)) {
          sel.value = cleanMgr;
          sel.dispatchEvent(new Event("change"));
          switchTab("gameday");
        } else {
          state.user = cleanMgr;
          initBootstrap().then(() => switchTab("gameday")).catch((err) => showToast(err.message, true));
        }
      });
    };

    paint();
    if (!dlg.open) {
      if (typeof dlg.showModal === "function") dlg.showModal();
      else dlg.setAttribute("open", "");
    }

    // Silent background hydration for any uncached endpoint
    const fetchQuiet = async (cacheKey, url) => {
      if (state.cache[cacheKey]) return;
      try {
        const res = await apiGet(url, { silent: true, timeoutMs: 60000 });
        state.cache[cacheKey] = res;
      } catch (_) {
        failedKeys.add(cacheKey);
      }
      paint();
    };
    fetchQuiet(rKey, `/api/rankings?${qs({ league_id: state.leagueId, week: state.week || null, healthy_only: state.rankingsHealthy })}`);
    fetchQuiet(hKey, `/api/history?${qs({ league_id: state.leagueId, season: state.histSeason, include_playoffs: state.histPlayoffs })}`);
    fetchQuiet(dKey, `/api/draft?${qs({ league_id: state.leagueId })}`);
  }

  function _renderDailyPlanHtml(data, planModel) {
    const { targetDate, days, openCalls, freeFlyers, tonightStarters, idleKeepStarters, lockedStarters } = planModel;
    const isToday = targetDate === planModel.todayDate;
    const dayStripHtml = days.length
      ? `<div class="ck-day-strip" role="group" aria-label="Choose schedule day">
          ${days.map((d) => `
            <button type="button" class="ck-day-btn${d.date === targetDate ? " active" : ""}" data-ck-planday="${escapeHtml(d.date)}" aria-pressed="${d.date === targetDate}">
              <div class="ck-day-name">${escapeHtml(d.shortDay)}</div>
              <div class="ck-day-sub">${d.isToday ? "Today" : `${d.count}g`}</div>
            </button>`).join("")}
        </div>`
      : "";

    const renderPlayerJumpRow = (row, rightHtml, subTxt, extraCls = "") => {
      const pid = String(row.player_id || "");
      return `
        <button type="button" class="ck-plan-row${extraCls ? ` ${extraCls}` : ""}" data-ck-jump="${escapeHtml(pid)}">
          <div class="ck-plan-row-id">
            ${renderPlayerAvatar(pid, row.player_name, row.team, { size: 28, showTeamCorner: false })}
            <div style="min-width:0;">
              <div class="ck-plan-row-title">${escapeHtml(row.player_name)} <span class="mono muted" style="font-size:10.5px;">${escapeHtml(row.slot || "")}</span></div>
              <div class="ck-plan-row-sub">${escapeHtml(subTxt)}</div>
            </div>
          </div>
          <div style="flex-shrink:0;">${rightHtml}</div>
        </button>`;
    };

    const movesItems = [];
    freeFlyers.forEach((f) => {
      movesItems.push(`
        <div class="ck-plan-card is-flyer">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <span class="ck-pill amber">SWAP ${escapeHtml(f.slot)} · ${escapeHtml(_shortDayName(targetDate) || "TODAY")}</span>
            ${f.lockCut != null ? `<span class="mono" style="font-size:11px;font-weight:700;color:var(--amber);">Lock ≥ ${f.lockCut.toFixed(1)}</span>` : ""}
          </div>
          <div style="font-size:12.5px;font-weight:700;">
            <span style="color:var(--rose);">OUT</span> ${escapeHtml(shortPlayerSurname(f.replaceStarter.player_name))} (${isToday ? "Off Today" : escapeHtml(f.replaceStarter.status || "Idle")}) → <span style="color:var(--emerald);">IN</span> ${escapeHtml(f.flyer.player_name)} (${escapeHtml(f.gameToday ? f.gameToday.label : "Playing")})
          </div>
          <div style="font-size:11.5px;color:var(--text-secondary);">Free-roll opportunity: bench flyer plays this slate while ${escapeHtml(shortPlayerSurname(f.replaceStarter.player_name))} is idle/ineligible. Inspect to preview Win% impact.</div>
          <div>
            <button type="button" class="btn btn-sm btn-ghost" data-ck-jump="${escapeHtml(f.flyer.player_id)}">Inspect ${escapeHtml(shortPlayerSurname(f.flyer.player_name))} →</button>
          </div>
        </div>`);
    });
    if (isToday) {
      openCalls.forEach((d) => {
        const isLock = d.recommendation === "LOCK";
        const deltaTxt = d.win_prob_delta_pct != null ? `${d.win_prob_delta_pct >= 0 ? "+" : ""}${Number(d.win_prob_delta_pct).toFixed(1)}%` : "";
        const cutTxt = d.win_opt_cutoff != null ? ` vs ${Number(d.win_opt_cutoff).toFixed(1)} cut` : "";
        movesItems.push(renderPlayerJumpRow(
          d,
          `<span class="ck-pill ${isLock ? "emerald" : "amber"}">${isLock ? "LOCK" : "PASS"} ${escapeHtml(deltaTxt)}</span>`,
          `${d.current_score != null ? Number(d.current_score).toFixed(1) : "—"}${cutTxt}`,
          isLock ? "urgent" : ""
        ));
      });
    }

    const tonightHtml = tonightStarters.length
      ? tonightStarters.map(({ row, game, cut }) => renderPlayerJumpRow(
          row,
          `<span class="mono" style="font-size:12px;font-weight:800;color:var(--cyan);">${cut != null ? `≥ ${cut.toFixed(1)}` : "FINAL"}</span>`,
          `${game ? game.label : "Scheduled"}${game && game.vegas_total ? ` · O/U ${Number(game.vegas_total).toFixed(0)}` : ""}`
        )).join("")
      : `<div class="ck-plan-card"><span class="muted" style="font-size:12px;">No unlocked starters scheduled on ${escapeHtml(_shortDayName(targetDate) || targetDate)}.</span></div>`;

    const idleHtml = idleKeepStarters.length
      ? idleKeepStarters.map((r) => renderPlayerJumpRow(
          r,
          `<span class="ck-pill">${escapeHtml(`${r.rem_games ?? 0}G LEFT`)}</span>`,
          `Next: ${r.next_game || "Upcoming"} · EV ${r.ev_total != null ? Number(r.ev_total).toFixed(1) : "—"}`
        )).join("")
      : `<div class="ck-plan-card"><span class="muted" style="font-size:12px;">All unlocked starters play on this slate.</span></div>`;

    const lockedHtml = lockedStarters.length
      ? lockedStarters.map((r) => renderPlayerJumpRow(
          r,
          `<span class="ck-pill emerald">${r.current_score != null ? Number(r.current_score).toFixed(1) : "LOCKED"}</span>`,
          `${r.locked_game_label || r.lock_source || "Sealed"}`
        )).join("")
      : `<div class="ck-plan-card"><span class="muted" style="font-size:12px;">No starters locked yet this week.</span></div>`;

    return `
      ${dayStripHtml}
      <div class="ck-plan-wrap">
        <div class="ck-plan-group">
          <div class="ck-plan-group-hdr amber">1 · Moves &amp; Decisions (${movesItems.length})</div>
          ${movesItems.length ? movesItems.join("") : `<div class="ck-plan-card"><span class="muted" style="font-size:12px;">No urgent swaps or open Lock/Pass calls for this slate.</span></div>`}
        </div>
        <div class="ck-plan-group">
          <div class="ck-plan-group-hdr cyan">2 · Starting ${isToday ? "Tonight" : escapeHtml(_shortDayName(targetDate))} — Lock Targets (${tonightStarters.length})</div>
          ${tonightHtml}
        </div>
        <div class="ck-plan-group">
          <div class="ck-plan-group-hdr">3 · Keep in Starters — Idle ${isToday ? "Today" : escapeHtml(_shortDayName(targetDate))} (${idleKeepStarters.length})</div>
          ${idleHtml}
        </div>
        <div class="ck-plan-group">
          <div class="ck-plan-group-hdr emerald">4 · Sealed / Locked (${lockedStarters.length})</div>
          ${lockedHtml}
        </div>
      </div>`;
  }

  function _syncStickyTopbarVar() {
    const tb = document.querySelector(".topbar");
    let stickyTop = 0;
    if (tb && getComputedStyle(tb).position === "sticky") {
      stickyTop = Math.round(tb.getBoundingClientRect().height);
    }
    document.documentElement.style.setProperty("--sb-sticky-top", `${stickyTop}px`);
    if (state._lastStickyTop !== stickyTop) {
      state._lastStickyTop = stickyTop;
      const view = document.getElementById("view-gameday");
      if (view && view.querySelector(".gd-sb-trigger")) {
        _wireScoreboardScrollDock();
      }
    }
  }

  function _wireScoreboardScrollDock() {
    if (state._gdSbObserver) {
      try { state._gdSbObserver.disconnect(); } catch (_) {}
      state._gdSbObserver = null;
    }
    const view = document.getElementById("view-gameday");
    const trigger = view && view.querySelector(".gd-sb-trigger");
    const compactBar = document.getElementById("gd-sb-compact-bar");
    const topBtn = document.getElementById("gd-sbc-top-btn");
    if (!view || !trigger || !compactBar) {
      if (view) view.classList.remove("sb-docked");
      return;
    }

    const scrollToTop = () => {
      const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      window.scrollTo({ top: 0, behavior: reduced ? "auto" : "smooth" });
    };
    compactBar.onclick = (e) => {
      if (!view.classList.contains("sb-docked")) return;
      if (e.target && e.target.closest && e.target.closest("#gd-sbc-top-btn")) return;
      scrollToTop();
    };
    if (topBtn) {
      topBtn.onclick = (e) => {
        e.stopPropagation();
        scrollToTop();
      };
    }

    const stickyTop = parseInt(getComputedStyle(document.documentElement).getPropertyValue("--sb-sticky-top"), 10) || 0;
    const applyDocked = (docked) => {
      view.classList.toggle("sb-docked", docked);
      compactBar.setAttribute("aria-hidden", docked ? "false" : "true");
      if (topBtn) topBtn.tabIndex = docked ? 0 : -1;
      if (docked) {
        const h = Math.round(compactBar.getBoundingClientRect().height);
        if (h > 0) view.style.setProperty("--sb-compact-h", `${h}px`);
      }
    };

    const obs = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (!entry) return;
        const docked = !entry.isIntersecting && entry.boundingClientRect.top <= stickyTop + 2;
        applyDocked(docked);
      },
      {
        root: null,
        threshold: [0],
        rootMargin: `-${stickyTop}px 0px 0px 0px`,
      }
    );
    obs.observe(trigger);
    state._gdSbObserver = obs;

    // Sync initial state immediately (e.g., after re-render while scrolled)
    const rect = trigger.getBoundingClientRect();
    applyDocked(rect.top <= stickyTop + 2 && window.scrollY > 24);
  }

  function renderGameDay(data) {
    state.lastRenderedGameDayData = data;
    state.myRosterId = data.my_roster_id;
    state.oppRosterId = data.opp_roster_id;
    state.savedLockState = extractSavedLockBundle(data);
    state.myLocks = state.savedLockState.myLocks;
    state.oppLocks = state.savedLockState.oppLocks;
    if (!data.is_simulated) {
      mirrorLocksToStorage(data);
    }
    if (state.lockMode === "save") {
      state.saveDraft = null;
    } else if (!state.simDraft) {
      state.simDraft = cloneLockBundle(state.savedLockState);
      state.simAppliedDraft = cloneLockBundle(state.savedLockState);
    } else if (!state.simAppliedDraft) {
      state.simAppliedDraft = cloneLockBundle(state.savedLockState);
    }

    const isSimMode = state.lockMode === "simulate";
    const simDelta = data.simulation_delta || null;
    const isSimActive = Boolean(data.is_simulated && simDelta && simDelta.has_changes);

    const _cloneLockRows = (rows) => (rows || []).map((r, idx) => {
      const ls = String(r.lock_source || "").trim();
      const cd = String(r.call_display || "").trim();
      return {
        ...r,
        _origIdx: idx,
        _dirty: false,
        _dirtySim: false,
        player_sub_badge: (ls && ls.toUpperCase() !== cd.toUpperCase()) ? ls : "",
        game_options: Array.isArray(r.game_options) ? r.game_options.map((o) => ({ ...o })) : [],
      };
    });
    const myTableRows = _cloneLockRows(data.my_lock_rows || data.decisions || []);
    const oppTableRows = _cloneLockRows(data.opp_lock_rows || []);
    if (isSimMode && state.simDraft && state.simAppliedDraft) {
      _hydrateRowsFromDraft("my", myTableRows, state.simDraft, state.simAppliedDraft, true);
      _hydrateRowsFromDraft("opp", oppTableRows, state.simDraft, state.simAppliedDraft, true);
    }
    state.activeTableRows = { my: myTableRows, opp: oppTableRows };

    updateTopbarFromMatchup(data);
    const view = document.getElementById("view-gameday");
    const margin = data.margin_mean;

    const mySavedCount = Object.values(state.myLocks).filter(Boolean).length;
    const oppSavedCount = Object.values(state.oppLocks).filter(Boolean).length;
    const simChangesCount = isSimActive ? Number(simDelta.n_changes || 0) : 0;
    const oppSimCount = isSimActive ? Number(simDelta.n_opp_changes || 0) : 0;

    // Scoreboard Band metrics
    const hasOpp = Boolean(data.opp);
    const winPctVal = (hasOpp && data.win_prob != null) ? Math.max(0, Math.min(100, Number(data.win_prob) * 100)) : null;
    const winPctTxt = winPctVal != null ? `${winPctVal.toFixed(1)}%` : "BYE";
    const loPct = data.win_prob_low != null ? Math.round(Number(data.win_prob_low) * 100) : null;
    const hiPct = data.win_prob_high != null ? Math.round(Number(data.win_prob_high) * 100) : null;
    const rangeTxt = (loPct != null && hiPct != null) ? `Range ${loPct}–${hiPct}%` : "";
    const sdTxt = data.margin_sd != null ? `SD ±${Number(data.margin_sd).toFixed(1)}` : "";
    const marginTxt = margin !== null ? `${margin >= 0 ? "+" : ""}${margin.toFixed(1)}` : "";

    const barLo = winPctVal != null ? (loPct != null ? Math.max(0, Math.min(winPctVal, loPct)) : Math.max(0, winPctVal - 5)) : 0;
    const barHi = winPctVal != null ? (hiPct != null ? Math.min(100, Math.max(winPctVal, hiPct)) : Math.min(100, winPctVal + 5)) : 0;
    const bandW = winPctVal != null ? Math.max(1.5, barHi - barLo) : 0;
    const sdLabel = data.margin_sd != null ? ` · ±${Number(data.margin_sd).toFixed(1)} SD` : "";

    const spread = winPctVal != null ? Math.max(3, barHi - barLo) : 0;
    const sdNum = data.margin_sd != null ? Number(data.margin_sd) : null;
    const feather = winPctVal != null ? Math.max(4, Math.min(18, spread * 0.42)) : 0;
    const gSolidEnd = Math.max(0, barLo - feather * 0.55);
    const gLoseStart = Math.min(100, barHi + feather * 0.55);
    const certaintyTxt = (sdNum != null && sdNum >= 28) || spread >= 24
      ? "Wide early variance"
      : ((sdNum != null && sdNum >= 16) || spread >= 13 ? "Moderate spread" : "High certainty");

    const myEvDeltaHtml = isSimActive ? _deltaPillHtml(simDelta.my_ev_delta, 1) : "";
    const oppEvDeltaHtml = (isSimActive && hasOpp) ? _deltaPillHtml(simDelta.opp_ev_delta, 1, "", { invert: true }) : "";
    const simBandDeltaTxt = (isSimActive && simDelta.win_prob_before != null && simDelta.win_prob_after != null)
      ? `Base ${(simDelta.win_prob_before * 100).toFixed(1)}% → ${(simDelta.win_prob_after * 100).toFixed(1)}% (${_fmtSigned(simDelta.win_prob_delta_pct, 1, "%")})`
      : "";

    const winBarAria = winPctVal != null
      ? `Win probability ${winPctVal.toFixed(1)} percent, plausible range ${Math.round(barLo)} to ${Math.round(barHi)} percent${sdLabel} (${certaintyTxt})`
      : "";

    const renderProbBarHtml = (extraCls = "") => winPctVal != null ? `
      <div class="gd-sb-bar gd-sb-prob-bar${extraCls ? ` ${extraCls}` : ""}" role="img" aria-label="${winBarAria}" style="--p-solid:${gSolidEnd.toFixed(1)}%;--p-lo:${barLo.toFixed(1)}%;--p-mid:${winPctVal.toFixed(1)}%;--p-hi:${barHi.toFixed(1)}%;--p-lose:${gLoseStart.toFixed(1)}%;">
        <div class="gd-sb-bar-track gd-sb-prob-track">
          <div class="gd-sb-prob-cloud" style="left:${Math.max(0, barLo - feather * 0.25).toFixed(1)}%;width:${Math.min(100, (barHi - barLo) + feather * 0.5).toFixed(1)}%" title="Plausible probability range: ${Math.round(barLo)}%–${Math.round(barHi)}%${sdLabel} (${certaintyTxt})"></div>
        </div>
        <span class="gd-sb-bar-mid" aria-hidden="true"></span>
        <span class="gd-sb-prob-tick" style="left:${barLo.toFixed(1)}%" aria-hidden="true"></span>
        <span class="gd-sb-prob-tick" style="left:${barHi.toFixed(1)}%" aria-hidden="true"></span>
        <span class="gd-sb-prob-point" style="left:${winPctVal.toFixed(1)}%" title="Predicted Win%: ${winPctVal.toFixed(1)}%" aria-hidden="true"></span>
      </div>` : "";

    const compactScoreboardHtml = `
      <div class="gd-sb-dock-anchor">
        <div class="gd-sb-compact-bar${isSimMode ? " is-sim" : ""}" id="gd-sb-compact-bar" role="region" aria-label="Compact matchup scoreboard" aria-hidden="true">
          <div class="gd-sbc-row">
            <div class="gd-sbc-team">
              <span class="gd-sbc-name">${escapeHtml(data.my.display_name)}</span>
              <span class="gd-sbc-pts-wrap"><span class="gd-sbc-pts mono">${data.my.mean.toFixed(1)}</span>${myEvDeltaHtml}</span>
            </div>
            <button type="button" class="gd-sbc-center is-clickable" data-open-matchup-sheet ${hasOpp ? "" : "disabled"} title="Open Matchup Analytics">
              ${isSimMode ? `<span class="gd-sbc-mode">SIM</span>` : ""}
              <span class="gd-sbc-win mono">${winPctTxt}</span>
              ${hasOpp && marginTxt ? `<span class="gd-sbc-margin mono">${marginTxt}</span>` : ""}
              ${hasOpp && loPct != null && hiPct != null ? `<span class="gd-sbc-range mono">${loPct}–${hiPct}%</span>` : ""}
            </button>
            <div class="gd-sbc-team right">
              ${hasOpp ? `<span class="gd-sbc-pts-wrap">${oppEvDeltaHtml}<span class="gd-sbc-pts mono">${data.opp.mean.toFixed(1)}</span></span><span class="gd-sbc-name">${escapeHtml(data.opp.display_name)}</span>` : `<span class="gd-sbc-name">Bye</span>`}
            </div>
            <button type="button" class="gd-sbc-top-btn" id="gd-sbc-top-btn" tabindex="-1" aria-label="Back to full scoreboard" title="Back to full scoreboard">
              <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 15l-6-6-6 6"/></svg>
            </button>
          </div>
          ${renderProbBarHtml("gd-sbc-bar")}
        </div>
      </div>`;

    const scoreboardBandHtml = `
      <section class="gd-scoreboard-band${isSimMode ? " is-sim" : ""}" aria-label="Matchup scoreboard">
        <div class="gd-sb-top">
          <div class="gd-sb-mode-wrap">
            <div class="gd-mode-toggle" role="group" aria-label="Lock interaction mode">
              <button type="button" class="gd-mode-btn lock-mode-btn${!isSimMode ? " active" : ""}" data-mode="save" aria-pressed="${!isSimMode ? "true" : "false"}">Live</button>
              <button type="button" class="gd-mode-btn lock-mode-btn${isSimMode ? " active" : ""}" data-mode="simulate" aria-pressed="${isSimMode ? "true" : "false"}">What-If</button>
            </div>
            <span class="gd-sb-state-lbl">${isSimMode ? "Sandbox · No Save" : `Wk ${data.week} · ${mySavedCount} you · ${oppSavedCount} opp`}</span>
          </div>
          <div class="gd-sb-actions">
            ${isSimActive ? `<span class="gd-sb-pill">${simChangesCount} unsaved sim</span>` : ""}
            ${(!isSimMode && mySavedCount) ? `<button type="button" class="gd-sb-clear-btn lock-clear-btn" id="clear-my-locks-btn">Clear (${mySavedCount})</button>` : ""}
          </div>
        </div>
        <div class="gd-sb-scores">
          <div class="gd-sb-team">
            <div class="gd-sb-team-name">${escapeHtml(data.my.display_name)}</div>
            <div class="gd-sb-team-pts">${data.my.mean.toFixed(1)}${myEvDeltaHtml}</div>
            <div class="gd-sb-team-sub">P10–90 ${data.my.p10.toFixed(0)}–${data.my.p90.toFixed(0)}</div>
          </div>
          <div class="gd-sb-center">
            <div class="gd-sb-win-val">${winPctTxt}</div>
            <div class="gd-sb-win-sub">${isSimMode ? `WHAT-IF · ${marginTxt || "UNSAVED"}` : (hasOpp ? `WIN · ${marginTxt}` : "BYE WEEK")}</div>
            ${(rangeTxt || sdTxt) && hasOpp ? `<div class="gd-sb-range">${[rangeTxt, sdTxt].filter(Boolean).join(" · ")}</div>` : ""}
            ${simBandDeltaTxt ? `<div class="gd-sb-sim-delta">${escapeHtml(simBandDeltaTxt)}</div>` : ""}
          </div>
          <div class="gd-sb-team right">
            <div class="gd-sb-team-name">${hasOpp ? escapeHtml(data.opp.display_name) : "Bye Week"}</div>
            <div class="gd-sb-team-pts">${hasOpp ? `${data.opp.mean.toFixed(1)}${oppEvDeltaHtml}` : "—"}</div>
            <div class="gd-sb-team-sub">${hasOpp ? `P10–90 ${data.opp.p10.toFixed(0)}–${data.opp.p90.toFixed(0)}` : "No opponent"}</div>
          </div>
        </div>
        ${winPctVal != null ? `
            <button type="button" class="gd-sb-bar-wrap is-clickable" data-open-matchup-sheet aria-label="Open Matchup Analytics sheet">
              ${renderProbBarHtml("")}
              <div class="gd-sb-bar-scale">
                <span>Floor <b>${Math.round(barLo)}%</b></span>
                <span class="mid">50% · ${certaintyTxt}</span>
                <span class="sd-hi">Ceil ${Math.round(barHi)}%${sdLabel} <b class="gd-sb-analytics-cue">Analytics ↗</b></span>
              </div>
            </button>` : ""}
        <span class="gd-sb-trigger" aria-hidden="true"></span>
      </section>`;

    const simBannerHtml = isSimActive ? _renderSimWorkbenchBanner(simDelta, data) : "";
    const simCompareHtml = _renderSimCompareTray();

    // Holistic Plans: sleek tactical hero summary + zero-horizontal-scroll comparison deck
    const holisticPlans = Array.isArray(data.holistic_plans) ? data.holistic_plans : [];
    const holisticMeta = data.holistic_meta || {};
    if (state.gdActivePlanIdx >= holisticPlans.length) state.gdActivePlanIdx = 0;
    const _planMeta = (cand) => {
      const pid = String(cand.plan_id || "");
      const nLk = Number(cand.n_locks || 0);
      if (pid === "recommended" || cand.is_recommended) return { badge: "BEST WIN%", title: "Max Win%", tone: "emerald" };
      if (pid === "next_best") return { badge: `LOCK ${nLk}`, title: `${nLk}-Lock Alternative`, tone: "cyan" };
      if (pid === "safest") return { badge: "SAFEST FLOOR", title: "Protect Floor", tone: "teal" };
      if (pid === "max_ev") return { badge: "MAX EV", title: "Highest Points", tone: "cyan" };
      if (pid === "high_ceiling") return { badge: "HIGH CEILING", title: "Chase Upside", tone: "amber" };
      if (pid === "pass_all" || nLk === 0) return { badge: "HOLD ALL", title: "Wait on Remaining", tone: "slate" };
      const cleanLbl = String(cand.label || "Plan").replace(/^[\p{Extended_Pictographic}\uFE0F\u200D\s]+/u, "").trim();
      return { badge: `${nLk} LOCK${nLk === 1 ? "" : "S"}`, title: cleanLbl || "Alternate Plan", tone: "slate" };
    };
    const _planLockChipsHtml = (cand, compact = false) => {
      const locks = Array.isArray(cand.locks) ? cand.locks : [];
      if (!locks.length) {
        return `<span class="gd-plan-wait-note">Wait on all open games for upcoming matchups</span>`;
      }
      return locks.map((l) => `
        <button type="button" class="gd-plan-lock-chip${compact ? " is-compact" : ""}" data-plan-inspect-pid="${escapeHtml(String(l.player_id || ""))}" title="Inspect ${escapeHtml(l.player_name)}">
          <span class="gd-plc-slot mono">${escapeHtml(l.slot)}</span>
          <span class="gd-plc-name">${escapeHtml(shortPlayerSurname(l.player_name))}</span>
          <span class="gd-plc-pts mono">${Number(l.score).toFixed(1)}</span>
        </button>`).join("");
    };
    const _planActionsHtml = (cand, idx) => {
      if (Number(cand.n_locks || 0) <= 0) {
        return `<span class="gd-plan-hold-pill">Baseline</span>`;
      }
      if (isSimMode) {
        return `<button type="button" class="btn btn-xs btn-sim sim-plan-btn" data-plan-idx="${idx}">Sim (${cand.n_locks})</button>`;
      }
      return `
        <button type="button" class="btn btn-xs gd-btn-lock apply-plan-btn" data-plan-idx="${idx}">Apply (${cand.n_locks})</button>
        <button type="button" class="btn btn-xs btn-sim sim-plan-btn" data-plan-idx="${idx}">Sim</button>`;
    };
    const renderPlanWrapHtml = () => {
      if (!holisticPlans.length) return "";
      if (state.gdActivePlanIdx >= holisticPlans.length) state.gdActivePlanIdx = 0;
      const pl = holisticPlans[state.gdActivePlanIdx];
      const pIdx = state.gdActivePlanIdx;
      const heroMeta = _planMeta(pl);
      const heroWp = pl.win_prob != null ? `${(Number(pl.win_prob) * 100).toFixed(1)}%` : "—";
      const heroDelta = pl.win_prob_delta_pct != null ? Number(pl.win_prob_delta_pct) : null;
      const heroDeltaHtml = heroDelta != null
        ? `<span class="gd-plan-delta ${heroDelta > 0 ? "is-pos" : heroDelta < 0 ? "is-neg" : "is-flat"} mono">${heroDelta >= 0 ? "+" : ""}${heroDelta.toFixed(1)}%</span>`
        : `<span class="gd-plan-delta is-flat mono">EV ${Number(pl.ev).toFixed(1)}</span>`;
      const chevronSvg = `<svg class="gd-plan-chev${state.gdPlansExpanded ? " is-open" : ""}" viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 6l4 4 4-4"/></svg>`;
      const toggleBtn = `<button type="button" class="gd-plan-toggle" data-toggle-plans aria-expanded="${state.gdPlansExpanded ? "true" : "false"}">${state.gdPlansExpanded ? "Hide Plans" : `Compare ${holisticPlans.length}`}${chevronSvg}</button>`;

      const allP10 = holisticPlans.map((c) => Number(c.p10)).filter(Number.isFinite);
      const allP90 = holisticPlans.map((c) => Number(c.p90)).filter(Number.isFinite);
      const scaleMin = allP10.length ? Math.min(...allP10) - 4 : 0;
      const scaleMax = allP90.length ? Math.max(...allP90) + 4 : 100;
      const span = Math.max(20, scaleMax - scaleMin);

      const cardsHtml = holisticPlans.map((cand, idx) => {
        const meta = _planMeta(cand);
        const wpStr = cand.win_prob != null ? `${(Number(cand.win_prob) * 100).toFixed(1)}%` : "—";
        const dNum = cand.win_prob_delta_pct != null ? Number(cand.win_prob_delta_pct) : null;
        const dCls = dNum == null ? "is-flat" : (dNum > 0 ? "is-pos" : (dNum < 0 ? "is-neg" : "is-flat"));
        const dTxt = dNum != null ? `${dNum >= 0 ? "+" : ""}${dNum.toFixed(1)}%` : "Baseline";
        const p10 = Number(cand.p10);
        const p90 = Number(cand.p90);
        const ev = Number(cand.ev);
        const leftPct = Math.max(0, Math.min(100, ((p10 - scaleMin) / span) * 100));
        const rightPct = Math.max(leftPct + 2, Math.min(100, ((p90 - scaleMin) / span) * 100));
        const evPct = Math.max(0, Math.min(100, ((ev - scaleMin) / span) * 100));
        const openTxt = (cand.open_slots || []).length ? cand.open_slots.join(", ") : "None";
        const lockCntTxt = Number(cand.n_locks || 0) === 0 ? "0 Locks" : `${cand.n_locks} Lock${cand.n_locks === 1 ? "" : "s"}`;
        return `
          <article class="gd-plan-card tone-${meta.tone}${cand.is_recommended ? " is-best" : ""}${idx === pIdx ? " is-active" : ""}">
            <header class="gd-plan-card-head">
              <div class="gd-plan-card-id">
                <div class="gd-plan-card-badges">
                  <span class="gd-plan-posture tone-${meta.tone}">${escapeHtml(meta.badge)}</span>
                  <span class="gd-plan-lkcnt mono">${escapeHtml(lockCntTxt)}</span>
                </div>
                <div class="gd-plan-card-title">${escapeHtml(meta.title)}</div>
              </div>
              <div class="gd-plan-card-win">
                <span class="gd-plan-card-wp mono">${wpStr}</span>
                <span class="gd-plan-delta ${dCls} mono">${dTxt}</span>
              </div>
            </header>
            <div class="gd-plan-range">
              <div class="gd-plan-range-track" role="img" aria-label="Score range P10 ${p10.toFixed(0)} to P90 ${p90.toFixed(0)}, expected ${ev.toFixed(1)}">
                <span class="gd-plan-range-fill tone-${meta.tone}" style="left:${leftPct.toFixed(1)}%;width:${(rightPct - leftPct).toFixed(1)}%;"></span>
                <span class="gd-plan-range-ev tone-${meta.tone}" style="left:${evPct.toFixed(1)}%;"></span>
              </div>
              <div class="gd-plan-stat-row mono">
                <span>EV <b>${ev.toFixed(1)}</b></span>
                <span>P10–90 <b>${p10.toFixed(0)}–${p90.toFixed(0)}</b></span>
                <span>SD <b>±${Number(cand.sd).toFixed(1)}</b></span>
              </div>
            </div>
            <div class="gd-plan-chips">${_planLockChipsHtml(cand)}</div>
            <footer class="gd-plan-card-foot">
              <span class="gd-plan-open-note">Open: <span class="mono">${escapeHtml(openTxt)}</span></span>
              <div class="gd-plan-card-actions">${_planActionsHtml(cand, idx)}</div>
            </footer>
          </article>`;
      }).join("");

      return `
        <section class="gd-plan-wrap" aria-label="Suggested lock plans">
          <div class="gd-plan-hero tone-${heroMeta.tone}">
            <div class="gd-plan-hero-top">
              <div class="gd-plan-hero-id">
                <span class="gd-plan-eyebrow">SUGGESTED PLAN</span>
                <span class="gd-plan-posture tone-${heroMeta.tone}">${escapeHtml(heroMeta.badge)}</span>
                <span class="gd-plan-hero-title">${escapeHtml(heroMeta.title)}</span>
              </div>
              <div class="gd-plan-hero-metrics">
                <span class="gd-plan-hero-wp mono">${heroWp}</span>
                ${heroDeltaHtml}
                ${toggleBtn}
              </div>
            </div>
            <div class="gd-plan-hero-bottom">
              <div class="gd-plan-chips">${_planLockChipsHtml(pl, true)}</div>
              <div class="gd-plan-hero-actions">${_planActionsHtml(pl, pIdx)}</div>
            </div>
          </div>
          <div class="gd-plan-details-panel"${state.gdPlansExpanded ? "" : " hidden"}>
            <div class="gd-plan-deck">${cardsHtml}</div>
            <div class="gd-plan-deck-foot">Checked <b>${Number(holisticMeta.total_combos || 0)}</b> collision-free slot combinations · Deltas vs Wait on All</div>
          </div>
        </section>`;
    };
    const plansHtml = renderPlanWrapHtml();

    // Opponent Monster Lock 1-tap nudge (when opponent has an unlocked standout game open)
    const oppNudgeRows = !IS_STATIC && hasOpp
      ? oppTableRows
        .filter((r) => {
          if (r.locked || r.auto_locked) return false;
          if (String(r.status || "").toUpperCase() !== "PLAYED_OPEN") return false;
          const cur = Number(r.current_score || 0);
          const ev = Number(r.ev_total || 999);
          return cur >= 42 || (ev > 0 && cur >= 1.35 * ev);
        })
        .sort((a, b) => Number(b.current_score || 0) - Number(a.current_score || 0))
        .slice(0, 2)
      : [];
    const oppNudgeHtml = (!state.gdDismissedOppNudge && oppNudgeRows.length)
      ? `<div class="gd-opp-nudge" id="gd-opp-nudge" role="status">
          <div class="gd-opp-nudge-items">
            <span>👀 Did <b>${escapeHtml(data.opp.display_name)}</b> lock ${oppNudgeRows.map((r) => `<b>${escapeHtml(r.player_name)}</b> (${Number(r.current_score).toFixed(1)})`).join(" or ")}?</span>
          </div>
          <div class="gd-opp-nudge-actions">
            ${oppNudgeRows.map((r) => `<button type="button" class="btn btn-xs btn-ghost gd-opp-nudge-btn" data-opp-nudge-pid="${escapeHtml(r.player_id)}" data-opp-nudge-slot="${escapeHtml(r.locked_slot || r.slot || "")}">Lock ${escapeHtml(shortPlayerSurname(r.player_name))}</button>`).join("")}
            <button type="button" class="icon-btn" id="gd-opp-nudge-dismiss" aria-label="Dismiss opponent lock suggestion" style="width:26px;height:26px;display:inline-flex;align-items:center;justify-content:center;"><svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M18 6L6 18M6 6l12 12"/></svg></button>
          </div>
        </div>`
      : "";

    // Decision Ledger rows
    const openPlayed = (data.decisions || [])
      .filter((d) => d.status === "PLAYED_OPEN")
      .sort((a, b) => (a.recommendation === "LOCK" ? 0 : 1) - (b.recommendation === "LOCK" ? 0 : 1) || Math.abs(b.win_prob_delta || 0) - Math.abs(a.win_prob_delta || 0));
    const lockNowCount = openPlayed.filter((d) => d.recommendation === "LOCK").length;
    const passCount = openPlayed.filter((d) => d.recommendation !== "LOCK").length;
    const lockedRosterRows = myTableRows.filter((r) => Boolean(r.locked));

    const filterKey = state.gdDecisionFilter || "open";
    const renderDecisionRow = (d, idx = 99) => {
      const pid = String(d.player_id);
      const isLockRec = d.recommendation === "LOCK";
      const isExp = Boolean(state.gdExpandedPids[pid]);
      const curVal = d.current_score != null ? Number(d.current_score) : null;
      const cutVal = d.win_opt_cutoff != null ? Number(d.win_opt_cutoff) : (d.ev_cutoff != null ? Number(d.ev_cutoff) : null);
      const barPct = (curVal != null && cutVal != null && cutVal > 0)
        ? Math.max(8, Math.min(100, Math.round((curVal / cutVal) * 76)))
        : 0;
      const aboveCut = (curVal != null && cutVal != null) ? curVal >= cutVal : isLockRec;
      const wpDeltaNum = d.win_prob_delta_pct != null ? Number(d.win_prob_delta_pct)
        : (d.win_prob_delta != null ? Number(d.win_prob_delta) * 100 : null);
      const wpDeltaStr = wpDeltaNum != null ? `${wpDeltaNum >= 0 ? "+" : ""}${wpDeltaNum.toFixed(1)}%` : "";
      const bestSlot = d.best_lock_slot || "";
      const remG = d.rem_games != null ? `${d.rem_games}G` : "";
      const avatarHtml = renderPlayerAvatar(d.player_id, d.player_name, d.team, {
        size: 36,
        eager: idx < 4,
        showTeamCorner: true,
      });
      const isHolisticOverride = isLockRec && (
        (wpDeltaNum != null && wpDeltaNum < 0) ||
        (d.standalone_recommendation && d.standalone_recommendation !== "LOCK")
      );
      const planOverrideTag = isHolisticOverride
        ? `<span class="gd-plan-override-tag" title="Included in Holistic Plan #1 for joint slot and Win% optimization">Plan #1</span>`
        : "";
      const slotOpts = Array.isArray(d.slot_options) ? d.slot_options : [];
      const slotStrip = slotOpts.length
        ? `<div class="slot-compare-strip">
            ${slotOpts.map((o) => {
              if (!o.available) return `<span class="slot-chip unavail" title="${escapeHtml(o.reason || "Occupied")}">${escapeHtml(o.slot)}</span>`;
              const winTxt = o.flex_win_prob != null ? ` · ${(o.flex_win_prob * 100).toFixed(1)}%` : "";
              const lbl = o.is_best ? `★ ${o.slot} · ${o.flex_ev.toFixed(1)}${winTxt}` : `${o.slot} · ${o.flex_ev_vs_best >= 0 ? "+" : ""}${o.flex_ev_vs_best.toFixed(1)}`;
              return `<button type="button" class="slot-chip slot-chip-btn${o.is_best ? " best" : ""}" data-pid="${escapeHtml(pid)}" data-slot="${escapeHtml(o.slot)}">${escapeHtml(lbl)}</button>`;
            }).join("")}
          </div>`
        : "";
      const rosterRow = myTableRows.find((r) => String(r.player_id) === pid);
      const earlierGameOpts = (rosterRow && Array.isArray(rosterRow.game_options) && rosterRow.game_options.length > 1)
        ? rosterRow.game_options
        : [];
      const earlierGameHtml = (!IS_STATIC && earlierGameOpts.length > 1)
        ? `<label class="gd-drawer-game-pick">
            <span>Earlier game locked?</span>
            <select class="gd-drawer-game-sel" data-pid="${escapeHtml(pid)}">
              <option value="">${escapeHtml(rosterRow.lock_game_auto_label || "Latest game")}</option>
              ${earlierGameOpts.map((go) => {
                const gv = String(go && typeof go === "object" ? (go.value ?? "") : go);
                const gl = String(go && typeof go === "object" ? (go.label ?? gv) : go);
                return `<option value="${escapeHtml(gv)}"${gv === String(rosterRow.lock_game_value || "") ? " selected" : ""}>${escapeHtml(gl)}</option>`;
              }).join("")}
            </select>
          </label>`
        : "";
      const stRec = d.standalone_recommendation ? String(d.standalone_recommendation) : "";
      const stCls = stRec === "LOCK" ? "badge-emerald" : "badge-amber";
      const stSlotTxt = d.standalone_best_slot ? ` → ${escapeHtml(d.standalone_best_slot)}` : "";
      const stDeltaTxt = d.standalone_win_prob_delta_pct != null
        ? ` (${d.standalone_win_prob_delta_pct >= 0 ? "+" : ""}${Number(d.standalone_win_prob_delta_pct).toFixed(1)}%)`
        : "";
      let ctaBtn;
      if (isSimMode) {
        ctaBtn = isLockRec
          ? `<button type="button" class="gd-ledger-cta gd-btn-lock whatif-lock-btn" data-pid="${escapeHtml(pid)}" data-slot="${escapeHtml(bestSlot)}" aria-pressed="false">Sim ${escapeHtml(bestSlot || "Lock")}</button>`
          : `<button type="button" class="gd-ledger-cta gd-btn-pass" data-expand-pid="${escapeHtml(pid)}" aria-expanded="${isExp ? "true" : "false"}">${isExp ? "Hide ▲" : "Pass ▾"}</button>`;
      } else {
        ctaBtn = isLockRec
          ? `<button type="button" class="gd-ledger-cta gd-btn-lock sim-lock-btn" data-pid="${escapeHtml(pid)}" data-slot="${escapeHtml(bestSlot)}" aria-pressed="false"${isHolisticOverride ? ' title="Holistic Plan #1 recommends locking for joint Win%"' : ""}>LOCK${bestSlot ? ` ${escapeHtml(bestSlot)}` : ""}</button>`
          : `<button type="button" class="gd-ledger-cta gd-btn-pass" data-expand-pid="${escapeHtml(pid)}" aria-expanded="${isExp ? "true" : "false"}">${isExp ? "Hide ▲" : "Pass ▾"}</button>`;
      }
      const drawerLockLbl = isLockRec
        ? `Lock${bestSlot ? ` at ${escapeHtml(bestSlot)}` : ""} in Sleeper`
        : `Lock Anyway${bestSlot ? ` (${escapeHtml(bestSlot)})` : ""}`;

      return `
        <div class="gd-ledger-row${isExp ? " is-expanded" : ""}" data-ledger-pid="${escapeHtml(pid)}">
          <div class="gd-ledger-main">
            ${avatarHtml}
            <button type="button" class="gd-ledger-id" data-expand-pid="${escapeHtml(pid)}" aria-expanded="${isExp ? "true" : "false"}">
              <div class="gd-ledger-name">${escapeHtml(d.player_name)}</div>
              <div class="gd-ledger-meta">
                <span>${escapeHtml(bestSlot || d.slot || "")}</span>
                ${remG ? `<span>· ${escapeHtml(remG)} left</span>` : ""}
                ${wpDeltaStr ? `<span class="mono gd-ledger-wp ${wpDeltaNum >= 0 ? "pos" : "neg"}">${escapeHtml(wpDeltaStr)} Win%</span>` : ""}
                ${planOverrideTag}
                <span class="gd-ledger-chev" aria-hidden="true">${isExp ? "▲" : "▾"}</span>
              </div>
            </button>
            <div class="gd-ledger-score">
              <div class="gd-ledger-pts mono">${curVal != null ? curVal.toFixed(1) : "—"}</div>
              <div class="gd-cut-bar"><span class="gd-cut-fill ${aboveCut ? "pos" : "neg"}" style="width:${barPct}%"></span></div>
              <div class="gd-ledger-cut mono">${cutVal != null ? `cut ${cutVal.toFixed(1)}` : "no cut"}</div>
            </div>
            <div class="gd-ledger-act">${ctaBtn}</div>
          </div>
          ${isExp ? `
            <div class="gd-ledger-drawer">
              <div class="gd-drawer-stats mono">
                ${cutVal != null ? `<span>Win% Cut <b>${cutVal.toFixed(1)}</b></span>` : ""}
                ${d.ev_cutoff != null ? `<span>EV Cut <b>${Number(d.ev_cutoff).toFixed(1)}</b></span>` : ""}
                ${d.ev_total != null ? `<span>Slot EV <b>${Number(d.ev_total).toFixed(1)}</b></span>` : ""}
                ${d.next_pred != null ? `<span>Next <b>${Number(d.next_pred).toFixed(1)}</b></span>` : ""}
              </div>
              <div class="gd-drawer-why">${d.why_html || ""}</div>
              ${stRec ? `<div class="call-standalone-row"><span class="muted">Standalone:</span> <span class="badge ${stCls}">${escapeHtml(stRec)}${stSlotTxt}${escapeHtml(stDeltaTxt)}</span>${d.holistic_action ? `<span class="muted"> · Reconciled with Plan #1</span>` : ""}</div>` : ""}
              ${slotStrip}
              ${earlierGameHtml}
              <div class="call-actions">
                ${isSimMode
                  ? `<button type="button" class="btn btn-sm btn-sim whatif-lock-btn" data-pid="${escapeHtml(pid)}" data-slot="${escapeHtml(bestSlot)}" aria-pressed="false">${isLockRec ? `Simulate Lock${bestSlot ? ` at ${escapeHtml(bestSlot)}` : ""}` : `Sim Lock Anyway${bestSlot ? ` (${escapeHtml(bestSlot)})` : ""}`}</button>`
                  : `<button type="button" class="btn btn-sm ${isLockRec ? "gd-btn-lock" : "btn-ghost"} sim-lock-btn" data-pid="${escapeHtml(pid)}" data-slot="${escapeHtml(bestSlot)}" aria-pressed="false">${drawerLockLbl}</button>
                     <button type="button" class="btn btn-sm btn-sim whatif-lock-btn" data-pid="${escapeHtml(pid)}" data-slot="${escapeHtml(bestSlot)}" aria-pressed="false">Simulate</button>`}
              </div>
            </div>` : ""}
        </div>`;
    };

    const renderLockedSummaryRow = (r, idx = 99) => `
      <div class="gd-ledger-row">
        <div class="gd-ledger-main">
          ${renderPlayerAvatar(r.player_id, r.player_name, r.team, { size: 36, eager: idx < 4, showTeamCorner: true })}
          <div class="gd-ledger-id">
            <div class="gd-ledger-name">${escapeHtml(r.player_name)}</div>
            <div class="gd-ledger-meta">
              <span>${escapeHtml(r.slot || "")}</span>
              ${r.locked_game_label ? `<span>· ${escapeHtml(r.locked_game_label)}</span>` : ""}
              <span class="badge ${badgeClassFor(r.lock_source)}">${escapeHtml(r.lock_source || "LOCKED")}</span>
            </div>
          </div>
          <div class="gd-ledger-score">
            <div class="gd-ledger-pts mono">${r.current_score != null ? Number(r.current_score).toFixed(1) : (r.ev_total != null ? Number(r.ev_total).toFixed(1) : "—")}</div>
            <div class="gd-ledger-cut mono">locked</div>
          </div>
          <div class="gd-ledger-act">
            <button type="button" class="gd-ledger-cta gd-btn-locked" data-goto-subtab="rosters">Edit</button>
          </div>
        </div>
      </div>`;

    const renderLedgerHtml = (fk = state.gdDecisionFilter || "open") => {
      if (fk === "locked") {
        return lockedRosterRows.length
          ? lockedRosterRows.map((r, i) => renderLockedSummaryRow(r, i)).join("")
          : `<div class="gd-empty-note">No locked players yet this week.</div>`;
      }
      if (fk === "all") {
        const combined = openPlayed.map((d, i) => renderDecisionRow(d, i)).join("") + lockedRosterRows.map((r, i) => renderLockedSummaryRow(r, openPlayed.length + i)).join("");
        return combined || `<div class="gd-empty-note">No open calls or locked players yet this week.</div>`;
      }
      const subset = fk === "lock"
        ? openPlayed.filter((d) => d.recommendation === "LOCK")
        : (fk === "pass" ? openPlayed.filter((d) => d.recommendation !== "LOCK") : openPlayed);
      return subset.length
        ? subset.map((d, i) => renderDecisionRow(d, i)).join("")
        : `<div class="gd-empty-note">${openPlayed.length ? "No open calls match this filter." : "No open post-game Lock/Pass decisions right now — upcoming games and saved locks live in Rosters."}</div>`;
    };
    const ledgerRowsHtml = renderLedgerHtml(filterKey);

    // 3×3 Interactive Court Grid from data.lineup
    const courtRows = (data.lineup || []).slice(0, 9);
    const courtGridHtml = courtRows.length
      ? `<div class="gd-court-grid">
          ${courtRows.map((p) => {
            const stUpper = String(p.status || "").toUpperCase();
            const isLck = stUpper.includes("LOCK");
            const isOut = stUpper === "OUT";
            const stCls = isLck ? "locked" : (isOut ? "out" : (stUpper === "PLAYED_OPEN" ? "open" : "upcoming"));
            const pts = p.sleeper_score != null ? Number(p.sleeper_score).toFixed(1) : (p.ev_total != null ? Number(p.ev_total).toFixed(1) : "—");
            const pidAttr = escapeHtml(p.player_id || "");
            const hint = stCls === "open" ? "Open decision — tap to review" : "Tap to view in Roster Tracker";
            return `
              <button type="button" class="gd-court-cell ${stCls}" data-court-pid="${pidAttr}" data-court-status="${stCls}" title="${escapeHtml(hint)}">
                <div class="gd-court-top">
                  <span class="gd-court-slot mono">${escapeHtml(p.slot || "UTIL")}</span>
                  <span class="gd-court-state">${escapeHtml(isLck ? "LOCKED" : (isOut ? "OUT" : (stUpper === "PLAYED_OPEN" ? "OPEN" : `${p.rem_games ?? 0}G`)))}</span>
                </div>
                <div class="gd-court-player">
                  ${renderPlayerAvatar(p.player_id, p.player_name, p.team, { size: 28, showTeamCorner: true })}
                  <span class="gd-court-name">${escapeHtml(shortPlayerSurname(p.player_name))}</span>
                </div>
                <div class="gd-court-pts mono">${pts} <span class="muted">EV ${p.ev_total != null ? Number(p.ev_total).toFixed(0) : "—"}</span></div>
              </button>`;
          }).join("")}
        </div>`
      : `<div class="gd-empty-note">Lineup data unavailable.</div>`;

    const _subAlias = { decisions: "plan", rosters: "tracker", charts: "court", analysis: "court", guide: "gameplan" };
    const subRaw = _subAlias[state.gdSubTab] || state.gdSubTab;
    const sub = ["court", "plan", "gameplan", "tracker"].includes(subRaw) ? subRaw : "court";
    state.gdSubTab = sub;
    const rSide = (hasOpp && state.gdRosterSide === "opp") ? "opp" : "my";
    const cSide = (hasOpp && state.gdCourtSide === "opp") ? "opp" : "my";

    const planModel = _computeDailyPlanModel(data);
    const activeCourtRows = _getCourtRows(data, cSide);
    const myCourtRowsAll = _getCourtRows(data, "my");
    const oppCourtRowsAll = hasOpp ? _getCourtRows(data, "opp") : [];
    const selectedPool = state.gdSelectedSide === "opp" && oppCourtRowsAll.length ? oppCourtRowsAll : myCourtRowsAll;
    let selectedRow = selectedPool.find((r) => String(r.player_id) === String(state.gdSelectedPid));
    if (!selectedRow) {
      const topDec = openPlayed[0];
      selectedRow = (topDec && myCourtRowsAll.find((r) => String(r.player_id) === String(topDec.player_id)))
        || myCourtRowsAll.find((r) => r.is_starter)
        || myCourtRowsAll[0]
        || null;
      if (selectedRow) {
        state.gdSelectedPid = String(selectedRow.player_id);
        state.gdSelectedSide = "my";
      }
    }

    const courtStarters = activeCourtRows.filter((r) => r.is_starter && !r.is_ir).slice(0, 9);
    const courtBench = activeCourtRows.filter((r) => !r.is_starter || r.is_ir);
    const ckStartersHtml = courtStarters.length
      ? `<div class="ck-tile-grid">${courtStarters.map((r) => _renderCourtTileHtml(r, cSide, String(r.player_id) === String(state.gdSelectedPid) && state.gdSelectedSide === cSide, null, planModel.todayDate, false)).join("")}</div>`
      : `<div class="gd-empty-note">Lineup data unavailable.</div>`;
    const ckBenchHtml = courtBench.length
      ? `<div class="ck-bench-grid">${courtBench.map((r) => _renderCourtTileHtml(r, cSide, String(r.player_id) === String(state.gdSelectedPid) && state.gdSelectedSide === cSide, cSide === "my" ? planModel.flyerMapByPid[String(r.player_id)] : null, planModel.todayDate, true)).join("")}</div>`
      : "";
    const planCount = planModel.freeFlyers.length + lockNowCount;
    view.classList.remove("subtab-analysis");
    view.classList.toggle("subtab-wide", sub === "gameplan" || sub === "tracker");

    view.innerHTML = `
      ${compactScoreboardHtml}
      ${scoreboardBandHtml}
      ${simBannerHtml}

      <div class="ck-cockpit-grid">
        <div class="ck-main-col">
          <div class="gd-subdeck">
            <div class="gd-subtabs" role="tablist" aria-label="Game-Day sections">
              <button type="button" role="tab" id="gd-tab-court" class="gd-subtab" data-gd-subtab="court" aria-selected="${sub === "court"}" tabindex="${sub === "court" ? "0" : "-1"}">Court</button>
              <button type="button" role="tab" id="gd-tab-plan" class="gd-subtab" data-gd-subtab="plan" aria-selected="${sub === "plan"}" tabindex="${sub === "plan" ? "0" : "-1"}">Daily Plan${planCount ? ` <span class="gd-tab-cnt">${planCount}</span>` : ""}</button>
              <button type="button" role="tab" id="gd-tab-gameplan" class="gd-subtab" data-gd-subtab="gameplan" aria-selected="${sub === "gameplan"}" tabindex="${sub === "gameplan" ? "0" : "-1"}">Gameplan</button>
              <button type="button" role="tab" id="gd-tab-tracker" class="gd-subtab" data-gd-subtab="tracker" aria-selected="${sub === "tracker"}" tabindex="${sub === "tracker" ? "0" : "-1"}">Tracker <span class="gd-tab-cnt muted">${mySavedCount}/9</span></button>
            </div>

            <div role="tabpanel" id="gd-panel-court" class="gd-panel" aria-labelledby="gd-tab-court"${sub === "court" ? "" : " hidden"}>
              <div id="gd-plan-slot-court">${plansHtml}</div>
              <div class="ck-grid-hdr" style="margin:8px 0 2px;">
                <div class="ck-grid-title-wrap">
                  <div class="ck-grid-title">${cSide === "my" ? "Starting 9" : escapeHtml(data.opp ? data.opp.display_name : "Opponent")}</div>
                  <div class="ck-grid-sub">${cSide === "my" ? `Locked: ${mySavedCount}/9 · ${openPlayed.length} open` : `Opp locked: ${oppSavedCount}/9`}</div>
                </div>
                ${hasOpp ? `
                  <div class="ck-side-toggle" role="group" aria-label="Toggle roster court view">
                    <button type="button" class="ck-side-btn${cSide === "my" ? " active" : ""}" data-ck-court-side="my">Mine</button>
                    <button type="button" class="ck-side-btn${cSide === "opp" ? " active" : ""}" data-ck-court-side="opp">Opp</button>
                  </div>` : ""}
              </div>
              ${ckStartersHtml}
              ${ckBenchHtml ? `
                <div class="ck-grid-hdr" style="margin-top:14px;">
                  <div class="ck-grid-title-wrap">
                    <div class="ck-grid-title">Bench &amp; IR (${courtBench.length} Slots)</div>
                  </div>
                </div>
                ${ckBenchHtml}` : ""}
              ${oppNudgeHtml}
              <div id="ck-mobile-analysis" style="margin-top:12px;"></div>
            </div>

            <div role="tabpanel" id="gd-panel-plan" class="gd-panel" aria-labelledby="gd-tab-plan"${sub === "plan" ? "" : " hidden"}>
              <div id="gd-plan-slot">${plansHtml}</div>
              <div id="ck-daily-plan-body" style="margin-top:8px;">${_renderDailyPlanHtml(data, planModel)}</div>
              <details class="ck-details" style="margin-top:10px;">
                <summary>Open Decisions Ledger (${openPlayed.length})</summary>
                <div class="ck-details-body" style="padding-top:8px;">
                  <div class="gd-ledger-toolbar">
                    <div class="gd-filter-row" role="group" aria-label="Filter decisions">
                      ${[
                        ["open", `Open (${openPlayed.length})`],
                        ["lock", `Lock (${lockNowCount})`],
                        ["pass", `Pass (${passCount})`],
                        ["locked", `Locked (${lockedRosterRows.length})`],
                        ["all", `All (${openPlayed.length + lockedRosterRows.length})`],
                      ].map(([k, lbl]) => `<button type="button" class="gd-filter-btn${filterKey === k ? " active" : ""}" data-dec-filter="${k}" aria-pressed="${filterKey === k}">${lbl}</button>`).join("")}
                    </div>
                    <button type="button" class="gd-inline-link" data-goto-subtab="tracker">Full Tracker →</button>
                  </div>
                  <div class="gd-ledger" id="gd-ledger-list">${ledgerRowsHtml}</div>
                </div>
              </details>
            </div>

            <div role="tabpanel" id="gd-panel-tracker" class="gd-panel" aria-labelledby="gd-tab-tracker"${sub === "tracker" ? "" : " hidden"}>
              ${hasOpp ? `
                <div class="gd-roster-switch" role="tablist" aria-label="Choose roster">
                  <button type="button" role="tab" class="gd-rswitch-btn" data-roster-side="my" aria-selected="${rSide === "my"}">My Team (${mySavedCount}/9)</button>
                  <button type="button" role="tab" class="gd-rswitch-btn" data-roster-side="opp" aria-selected="${rSide === "opp"}">Opp · ${escapeHtml(data.opp.display_name)} (${oppSavedCount}/9)</button>
                </div>` : ""}
              <div id="gd-roster-pane-my"${rSide === "my" ? "" : " hidden"}>
                <div class="gd-panel-head">
                  <div>
                    <div class="section-title">Your Roster Lock-In Tracker</div>
                    <div class="section-sub">${isSimMode ? "Stage What-If edits, then click Run Simulation" : "Stage locks, slots, or earlier games, then click Save & Recalculate"}</div>
                  </div>
                  <div class="lock-save-actions">
                    <button class="btn btn-sm lock-discard-btn hidden" id="discard-locks-btn-my" type="button">Discard</button>
                    <button class="btn btn-sm lock-save-btn" id="save-locks-btn-my" type="button" disabled>${isSimMode ? "Run Simulation" : "Save & Recalc"}</button>
                  </div>
                </div>
                <div id="gd-matrix-table"></div>
              </div>
              ${hasOpp ? `
                <div id="gd-roster-pane-opp"${rSide === "opp" ? "" : " hidden"}>
                  <div class="gd-panel-head">
                    <div>
                      <div class="section-title">Opponent Tracker (${escapeHtml(data.opp.display_name)})</div>
                      <div class="section-sub">${isSimMode ? "Stage opponent locks to preview Win% impact" : "Track opponent locks & slots to sharpen Win Odds"}</div>
                    </div>
                    <div class="lock-save-actions">
                      <button class="btn btn-sm lock-discard-btn hidden" id="discard-locks-btn-opp" type="button">Discard</button>
                      <button class="btn btn-sm lock-save-btn" id="save-locks-btn-opp" type="button" disabled>${isSimMode ? "Run Simulation" : "Save & Recalc"}</button>
                      ${isSimMode
                        ? (oppSimCount > 0 ? `<button type="button" class="btn btn-sm btn-ghost lock-clear-btn" id="reset-opp-sim-btn">Reset Opp (${oppSimCount})</button>` : "")
                        : (oppSavedCount ? `<button type="button" class="btn btn-sm lock-clear-btn" id="clear-opp-locks-btn">Clear Opp (${oppSavedCount})</button>` : "")}
                    </div>
                  </div>
                  <div id="gd-opp-table"></div>
                </div>` : ""}
            </div>

            <div role="tabpanel" id="gd-panel-gameplan" class="gd-panel" aria-labelledby="gd-tab-gameplan"${sub === "gameplan" ? "" : " hidden"}>
              <div id="view-guide" class="gd-guide-mount"></div>
            </div>
          </div>
        </div>

        <aside class="ck-inspector-col" aria-label="Selected player inspector and matchup trajectory">
          <div id="ck-desktop-inspector"></div>
          <div id="ck-desktop-analysis"></div>
        </aside>
      </div>

      ${simCompareHtml}

      ${renderMethodologyHtml("gameday")}

      <div id="pending-locks-bar" class="pending-locks-bar hidden${isSimMode ? " is-sim" : ""}" role="status" aria-live="polite">
        <span id="pending-locks-msg" class="pending-locks-msg">0 unsaved lock changes</span>
        <button id="pending-discard-btn" class="btn btn-sm lock-discard-btn" type="button">Discard</button>
        <button id="pending-save-btn" class="btn btn-sm ${isSimMode ? "btn-sim" : "gd-btn-lock"} lock-save-btn" type="button">${isSimMode ? "Run Simulation" : "Save & Recalc"}</button>
      </div>
    `;

    // Bind clickable Win% scoreboard bar & compact bar to Matchup Analytics Sheet
    view.querySelectorAll("[data-open-matchup-sheet]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!hasOpp) return;
        _openMatchupAnalyticsSheet({ kind: "gameday", data });
      });
    });

    // Sub-tab switching + keyboard navigation (ArrowLeft / ArrowRight / Home / End)
    const subBtns = [...view.querySelectorAll("[data-gd-subtab]")];
    const activateGdSubTab = (targetSub, focusTab = false) => {
      if (targetSub === "analysis" || targetSub === "charts") {
        if (hasOpp) _openMatchupAnalyticsSheet({ kind: "gameday", data });
        return;
      }
      const canon = ({ decisions: "plan", rosters: "tracker", guide: "gameplan" })[targetSub] || targetSub;
      state.gdSubTab = ["court", "plan", "gameplan", "tracker"].includes(canon) ? canon : "court";
      subBtns.forEach((b) => {
        const on = b.dataset.gdSubtab === state.gdSubTab;
        b.setAttribute("aria-selected", on ? "true" : "false");
        b.tabIndex = on ? 0 : -1;
        if (on && focusTab) b.focus();
      });
      ["court", "plan", "gameplan", "tracker"].forEach((k) => {
        const panel = document.getElementById(`gd-panel-${k}`);
        if (panel) panel.hidden = (k !== state.gdSubTab);
      });
      view.classList.remove("subtab-analysis");
      view.classList.toggle("subtab-wide", state.gdSubTab === "gameplan" || state.gdSubTab === "tracker");
      if (state.gdSubTab === "gameplan") {
        loadGuide(false).catch((err) => {
          const gEl = document.getElementById("view-guide");
          if (gEl) gEl.innerHTML = `<div class="glass-card"><div class="kpi-lbl kpi-neg">Load Error</div><div class="call-why">${escapeHtml(err.message)}</div></div>`;
        });
      }
      if (state.gdSubTab === "tracker") {
        window.dispatchEvent(new Event("resize"));
      }
    };
    if (sub === "gameplan") {
      loadGuide(false).catch((err) => {
        const gEl = document.getElementById("view-guide");
        if (gEl) gEl.innerHTML = `<div class="glass-card"><div class="kpi-lbl kpi-neg">Load Error</div><div class="call-why">${escapeHtml(err.message)}</div></div>`;
      });
    }

    // Mount Desktop Right-Column Editorial Player Card + Stacked Analysis Card
    const deskInsEl = document.getElementById("ck-desktop-inspector");
    const deskAnEl = document.getElementById("ck-desktop-analysis");
    const mobAnEl = document.getElementById("ck-mobile-analysis");
    const openPlanFn = () => activateGdSubTab("plan");
    if (deskInsEl && selectedRow) {
      _renderEditorialInspector(deskInsEl, data, selectedRow, state.gdSelectedSide, { isMobileSheet: false, onOpenPlan: openPlanFn });
    }
    if (deskAnEl) {
      _renderCockpitAnalysisCard(deskAnEl, data, isSimMode);
    }
    if (mobAnEl && window.innerWidth < 1080) {
      _renderCockpitAnalysisCard(mobAnEl, data, isSimMode);
    }

    // Wire Court Mine / Opp toggle
    view.querySelectorAll("[data-ck-court-side]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextSide = btn.dataset.ckCourtSide === "opp" ? "opp" : "my";
        if (nextSide === state.gdCourtSide) return;
        state.gdCourtSide = nextSide;
        const pool = _getCourtRows(data, nextSide);
        if (pool[0]) {
          state.gdSelectedPid = String(pool[0].player_id);
          state.gdSelectedSide = nextSide;
        }
        renderGameDay(data);
      });
    });

    // Wire Court Tile click (desktop updates sticky Editorial Card; mobile opens native bottom-sheet <dialog>)
    view.querySelectorAll("[data-ck-pid]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pid = String(btn.dataset.ckPid || "");
        const side = btn.dataset.ckSide === "opp" ? "opp" : "my";
        const pool = _getCourtRows(data, side);
        const row = pool.find((r) => String(r.player_id) === pid);
        if (!row) return;
        state.gdSelectedPid = pid;
        state.gdSelectedSide = side;
        view.querySelectorAll("[data-ck-pid]").forEach((t) => {
          const on = t.dataset.ckPid === pid && (t.dataset.ckSide === "opp" ? "opp" : "my") === side;
          t.classList.toggle("is-selected", on);
          t.setAttribute("aria-pressed", on ? "true" : "false");
        });
        if (window.innerWidth >= 1080 && deskInsEl) {
          _renderEditorialInspector(deskInsEl, data, row, side, { isMobileSheet: false, onOpenPlan: openPlanFn });
        } else {
          _openPlayerSheet(data, row, side, openPlanFn);
        }
      });
    });

    // Wire Daily Plan day selector & player jump buttons
    const bindPlanInteractions = () => {
      const planBody = document.getElementById("ck-daily-plan-body");
      if (!planBody) return;
      planBody.querySelectorAll("[data-ck-planday]").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.gdPlanDay = btn.dataset.ckPlanday;
          const nextModel = _computeDailyPlanModel(data);
          planBody.innerHTML = _renderDailyPlanHtml(data, nextModel);
          bindPlanInteractions();
        });
      });
      planBody.querySelectorAll("[data-ck-jump]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const pid = String(btn.dataset.ckJump || "");
          const row = myCourtRowsAll.find((r) => String(r.player_id) === pid);
          if (!row) return;
          state.gdSelectedPid = pid;
          state.gdSelectedSide = "my";
          if (window.innerWidth >= 1080 && deskInsEl) {
            _renderEditorialInspector(deskInsEl, data, row, "my", { isMobileSheet: false, onOpenPlan: openPlanFn });
          } else {
            _openPlayerSheet(data, row, "my", openPlanFn);
          }
        });
      });
    };
    bindPlanInteractions();
    subBtns.forEach((btn, idx) => {
      btn.addEventListener("click", () => activateGdSubTab(btn.dataset.gdSubtab));
      btn.addEventListener("keydown", (e) => {
        let next = -1;
        if (e.key === "ArrowRight") next = (idx + 1) % subBtns.length;
        else if (e.key === "ArrowLeft") next = (idx - 1 + subBtns.length) % subBtns.length;
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = subBtns.length - 1;
        if (next >= 0) {
          e.preventDefault();
          activateGdSubTab(subBtns[next].dataset.gdSubtab, true);
        }
      });
    });
    view.querySelectorAll("[data-goto-subtab]").forEach((btn) => {
      btn.addEventListener("click", () => activateGdSubTab(btn.dataset.gotoSubtab));
    });

    // Roster My/Opp switcher
    const rSwitchBtns = [...view.querySelectorAll("[data-roster-side]")];
    rSwitchBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.gdRosterSide = btn.dataset.rosterSide;
        rSwitchBtns.forEach((b) => b.setAttribute("aria-selected", b.dataset.rosterSide === state.gdRosterSide ? "true" : "false"));
        const myP = document.getElementById("gd-roster-pane-my");
        const oppP = document.getElementById("gd-roster-pane-opp");
        if (myP) myP.hidden = state.gdRosterSide !== "my";
        if (oppP) oppP.hidden = state.gdRosterSide !== "opp";
        window.dispatchEvent(new Event("resize"));
      });
    });

    const bindPlanControls = () => {
      const slots = [document.getElementById("gd-plan-slot"), document.getElementById("gd-plan-slot-court")].filter(Boolean);
      slots.forEach((slot) => {
        const toggleBtn = slot.querySelector("[data-toggle-plans]");
        if (toggleBtn) {
          toggleBtn.addEventListener("click", () => {
            state.gdPlansExpanded = !state.gdPlansExpanded;
            slots.forEach((s) => { s.innerHTML = renderPlanWrapHtml(); });
            bindPlanControls();
            const focusToggle = slot.querySelector("[data-toggle-plans]");
            if (focusToggle) focusToggle.focus();
          });
        }
        slot.querySelectorAll("[data-select-plan-idx]").forEach((btn) => {
          btn.addEventListener("click", () => {
            state.gdActivePlanIdx = Number(btn.dataset.selectPlanIdx) || 0;
            slots.forEach((s) => { s.innerHTML = renderPlanWrapHtml(); });
            bindPlanControls();
          });
        });
        slot.querySelectorAll(".apply-plan-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            const pl = holisticPlans[Number(btn.dataset.planIdx)];
            if (pl && Array.isArray(pl.locks)) stagePlanLocks(pl.locks, pl.label, false);
          });
        });
        slot.querySelectorAll(".sim-plan-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            const pl = holisticPlans[Number(btn.dataset.planIdx)];
            if (!pl || !Array.isArray(pl.locks)) return;
            const hadExistingSimDiffs = Boolean(
              state.lockMode === "simulate" &&
              state.simDraft &&
              draftHasDiffs(state.simDraft, state.simAppliedDraft || state.savedLockState)
            );
            stagePlanLocks(pl.locks, pl.label, true);
            if (!hadExistingSimDiffs) runPendingSimulation();
          });
        });
        slot.querySelectorAll("[data-plan-inspect-pid]").forEach((btn) => {
          btn.addEventListener("click", () => {
            const pid = String(btn.dataset.planInspectPid || "");
            const row = myCourtRowsAll.find((r) => String(r.player_id) === pid);
            if (!row) return;
            state.gdSelectedPid = pid;
            state.gdSelectedSide = "my";
            if (window.innerWidth >= 1080 && deskInsEl) {
              _renderEditorialInspector(deskInsEl, data, row, "my", { isMobileSheet: false, onOpenPlan: openPlanFn });
            } else {
              _openPlayerSheet(data, row, "my", openPlanFn);
            }
          });
        });
        if (IS_STATIC) {
          slot.querySelectorAll(".apply-plan-btn, .sim-plan-btn").forEach((el) => {
            el.disabled = true;
            el.title = STATIC_LOCK_TIP;
          });
        }
      });
    };

    const bindLedgerControls = () => {
      const list = document.getElementById("gd-ledger-list");
      if (!list) return;
      list.querySelectorAll("[data-goto-subtab]").forEach((btn) => {
        btn.addEventListener("click", () => activateGdSubTab(btn.dataset.gotoSubtab));
      });
      list.querySelectorAll("[data-expand-pid]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const pid = btn.dataset.expandPid;
          if (state.gdExpandedPids[pid]) delete state.gdExpandedPids[pid];
          else state.gdExpandedPids[pid] = true;
          list.innerHTML = renderLedgerHtml(state.gdDecisionFilter || "open");
          bindLedgerControls();
          syncDecisionLedgerStagedUI();
          const focusEl = list.querySelector(`.gd-ledger-id[data-expand-pid="${CSS.escape ? CSS.escape(pid) : pid}"]`);
          if (focusEl) focusEl.focus();
        });
      });
      list.querySelectorAll(".gd-drawer-game-sel").forEach((sel) => {
        sel.addEventListener("change", () => {
          const pid = String(sel.dataset.pid || "");
          const rosterRow = myTableRows.find((r) => String(r.player_id) === pid);
          if (rosterRow) {
            handleLockSelectChange("my", state.myRosterId, rosterRow, sel.value, sel, { key: "lock_game_value" });
          }
        });
      });
      list.querySelectorAll(".sim-lock-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (btn.classList.contains("is-staged-btn")) unstageCardLockEdit("my", btn.dataset.pid);
          else stageCardLockEdit("my", btn.dataset.pid, btn.dataset.slot || null, false);
        });
      });
      list.querySelectorAll(".whatif-lock-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (state.lockMode === "simulate" && btn.classList.contains("is-staged-btn")) {
            unstageCardLockEdit("my", btn.dataset.pid);
          } else {
            const hadExistingSimDiffs = Boolean(
              state.lockMode === "simulate" &&
              state.simDraft &&
              draftHasDiffs(state.simDraft, state.simAppliedDraft || state.savedLockState)
            );
            stageCardLockEdit("my", btn.dataset.pid, btn.dataset.slot || null, true);
            if (!IS_STATIC && !state.simBusy && !hadExistingSimDiffs) {
              runPendingSimulation();
            }
          }
        });
      });
      list.querySelectorAll(".slot-chip-btn").forEach((btn) => {
        btn.addEventListener("click", () => stageCardLockEdit("my", btn.dataset.pid, btn.dataset.slot || null, state.lockMode === "simulate"));
      });
      if (IS_STATIC) {
        list.querySelectorAll(".sim-lock-btn, .whatif-lock-btn, .slot-chip-btn").forEach((el) => {
          el.disabled = true;
          el.title = STATIC_LOCK_TIP;
        });
      }
    };

    bindPlanControls();
    bindLedgerControls();

    const oppNudgeEl = document.getElementById("gd-opp-nudge");
    if (oppNudgeEl) {
      oppNudgeEl.querySelectorAll(".gd-opp-nudge-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          stageCardLockEdit("opp", btn.dataset.oppNudgePid, btn.dataset.oppNudgeSlot || null, state.lockMode === "simulate");
          oppNudgeEl.remove();
        });
      });
      const dismissBtn = document.getElementById("gd-opp-nudge-dismiss");
      if (dismissBtn) {
        dismissBtn.addEventListener("click", () => {
          state.gdDismissedOppNudge = true;
          oppNudgeEl.remove();
        });
      }
    }

    // Decision filter buttons (in-place update — zero full-view rebuild)
    const filterBtns = [...view.querySelectorAll("[data-dec-filter]")];
    filterBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.gdDecisionFilter = btn.dataset.decFilter;
        filterBtns.forEach((b) => {
          const on = b.dataset.decFilter === state.gdDecisionFilter;
          b.classList.toggle("active", on);
          b.setAttribute("aria-pressed", on ? "true" : "false");
        });
        const list = document.getElementById("gd-ledger-list");
        if (list) {
          list.innerHTML = renderLedgerHtml(state.gdDecisionFilter);
          bindLedgerControls();
          syncDecisionLedgerStagedUI();
        }
      });
    });

    // Interactive 3×3 Court Grid cell jump
    view.querySelectorAll(".gd-court-cell[data-court-pid]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pid = String(btn.dataset.courtPid || "");
        const st = btn.dataset.courtStatus || "";
        if (!pid) return;
        const escPid = CSS.escape ? CSS.escape(pid) : pid;
        if (st === "open") {
          state.gdDecisionFilter = "open";
          state.gdExpandedPids[pid] = true;
          filterBtns.forEach((b) => {
            const on = b.dataset.decFilter === "open";
            b.classList.toggle("active", on);
            b.setAttribute("aria-pressed", on ? "true" : "false");
          });
          const list = document.getElementById("gd-ledger-list");
          if (list) {
            list.innerHTML = renderLedgerHtml("open");
            bindLedgerControls();
            syncDecisionLedgerStagedUI();
          }
          activateGdSubTab("decisions");
          const target = view.querySelector(`.gd-ledger-row[data-ledger-pid="${escPid}"]`);
          if (target) {
            target.scrollIntoView({ behavior: "smooth", block: "center" });
            target.classList.add("gd-court-flash");
            setTimeout(() => target.classList.remove("gd-court-flash"), 1400);
          }
        } else {
          state.gdRosterSide = "my";
          rSwitchBtns.forEach((b) => b.setAttribute("aria-selected", b.dataset.rosterSide === "my" ? "true" : "false"));
          const myP = document.getElementById("gd-roster-pane-my");
          const oppP = document.getElementById("gd-roster-pane-opp");
          if (myP) myP.hidden = false;
          if (oppP) oppP.hidden = true;
          activateGdSubTab("rosters");
          requestAnimationFrame(() => {
            const target = document.querySelector(`#gd-matrix-table [data-pid="${escPid}"]`);
            if (target) {
              target.scrollIntoView({ behavior: "smooth", block: "center" });
              target.classList.add("gd-court-flash");
              setTimeout(() => target.classList.remove("gd-court-flash"), 1400);
            }
          });
        }
      });
    });

    view.querySelectorAll(".lock-mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (state.simBusy) return;
        const targetMode = btn.dataset.mode;
        if (targetMode === state.lockMode) return;
        if (targetMode === "simulate") {
          _switchToSimModeStaged();
        } else {
          if (isSimActive || (state.simDraft && draftHasDiffs(state.simDraft, state.savedLockState))) {
            discardSimulation(true);
          } else {
            state.lockMode = "save";
            state.saveDraft = null;
            state.simDraft = null;
            state.simAppliedDraft = null;
            state.simMatchupData = null;
            const openStates = [...view.querySelectorAll("details")].map((d) => d.open);
            const base = state.cache[_savedGameDayKey()];
            if (base) {
              renderGameDay(base);
              _restoreDetailsState(view, openStates);
            }
          }
        }
      });
    });

    const simCommitBtn = document.getElementById("sim-commit-btn");
    if (simCommitBtn) simCommitBtn.addEventListener("click", () => commitSimulatedLocks());
    const simDiscardBtn = document.getElementById("sim-discard-btn");
    if (simDiscardBtn) simDiscardBtn.addEventListener("click", () => discardSimulation(true));
    const simJumpCompareBtn = document.getElementById("sim-jump-compare-btn");
    if (simJumpCompareBtn) {
      simJumpCompareBtn.addEventListener("click", () => {
        state.simCompareOpen = true;
        const body = view.querySelector(".sim-compare-body");
        if (body) body.classList.remove("hidden");
        const tog = document.getElementById("sim-cmp-toggle-btn");
        if (tog) {
          tog.textContent = "Collapse ▾";
          tog.setAttribute("aria-expanded", "true");
        }
        const card = document.getElementById("sim-compare-card");
        if (card) card.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }
    const simCmpToggleBtn = document.getElementById("sim-cmp-toggle-btn");
    if (simCmpToggleBtn) {
      simCmpToggleBtn.addEventListener("click", () => {
        state.simCompareOpen = !state.simCompareOpen;
        const body = view.querySelector(".sim-compare-body");
        if (body) body.classList.toggle("hidden", !state.simCompareOpen);
        simCmpToggleBtn.textContent = state.simCompareOpen ? "Collapse ▾" : "Expand ▸";
        simCmpToggleBtn.setAttribute("aria-expanded", state.simCompareOpen ? "true" : "false");
      });
    }
    const simCmpOverlayAllBtn = document.getElementById("sim-cmp-overlay-all-btn");
    if (simCmpOverlayAllBtn) simCmpOverlayAllBtn.addEventListener("click", () => toggleAllChartOverlays());
    const simCmpClearBtn = document.getElementById("sim-cmp-clear-btn");
    if (simCmpClearBtn) {
      simCmpClearBtn.addEventListener("click", () => {
        clearSimHistory();
        _persistSimHistory();
        const openStates = [...view.querySelectorAll("details")].map((d) => d.open);
        const activeData = state.lastRenderedGameDayData || state.cache[_savedGameDayKey()];
        if (activeData) {
          renderGameDay(activeData);
          _restoreDetailsState(view, openStates);
        }
        showToast("Cleared simulation comparison history.");
      });
    }
    view.querySelectorAll(".sim-cmp-overlay-cb").forEach((cb) => {
      cb.addEventListener("change", () => {
        const sid = cb.dataset.simId;
        if (sid !== "baseline" && cb.checked) {
          const entry = state.simHistory.find((e) => e.id === sid);
          if (!entry || !entry.data) {
            cb.checked = false;
            showToast("Click Load & View first to compute this scenario's curve.");
            return;
          }
        }
        if (cb.checked) state.simOverlayIds[sid] = true;
        else delete state.simOverlayIds[sid];
        refreshDistChartOverlay();
      });
    });
    view.querySelectorAll(".sim-cmp-expand-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sid = btn.dataset.simId;
        if (state.simExpandedIds[sid]) delete state.simExpandedIds[sid];
        else state.simExpandedIds[sid] = true;
        const openStates = [...view.querySelectorAll("details")].map((d) => d.open);
        const activeData = state.lastRenderedGameDayData || state.cache[_savedGameDayKey()];
        if (activeData) {
          renderGameDay(activeData);
          _restoreDetailsState(view, openStates);
        }
      });
    });
    view.querySelectorAll(".sim-cmp-view-btn").forEach((btn) => btn.addEventListener("click", () => viewSimHistoryEntry(btn.dataset.simId)));
    view.querySelectorAll(".sim-cmp-tweak-btn").forEach((btn) => btn.addEventListener("click", () => tweakSimHistoryEntry(btn.dataset.simId)));
    view.querySelectorAll(".sim-cmp-save-btn").forEach((btn) => btn.addEventListener("click", () => commitSimHistoryEntry(btn.dataset.simId)));
    view.querySelectorAll(".sim-cmp-rename-btn").forEach((btn) => btn.addEventListener("click", () => renameSimHistoryEntry(btn.dataset.simId)));
    view.querySelectorAll(".sim-cmp-del-btn").forEach((btn) => btn.addEventListener("click", () => deleteSimHistoryEntry(btn.dataset.simId)));
    view.querySelectorAll(".sim-revert-chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => revertSingleSimChange(btn.dataset.side || "my", btn.dataset.pid));
    });

    view.querySelectorAll(".lock-save-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (state.lockMode === "simulate") runPendingSimulation();
        else savePendingLocksAndRecalc();
      });
    });
    view.querySelectorAll(".lock-discard-btn").forEach((btn) => btn.addEventListener("click", () => discardPendingEdits()));
    const clearMyBtn = document.getElementById("clear-my-locks-btn");
    if (clearMyBtn) clearMyBtn.addEventListener("click", () => clearSavedLocks(state.myRosterId, data.my.display_name));
    const clearOppBtn = document.getElementById("clear-opp-locks-btn");
    if (clearOppBtn) clearOppBtn.addEventListener("click", () => clearSavedLocks(state.oppRosterId, data.opp.display_name));
    const resetOppSimBtn = document.getElementById("reset-opp-sim-btn");
    if (resetOppSimBtn) resetOppSimBtn.addEventListener("click", () => resetOppSimulation());
    if (IS_STATIC) {
      view.querySelectorAll(".sim-lock-btn, .whatif-lock-btn, .slot-chip-btn, .apply-plan-btn, .sim-plan-btn, .lock-clear-btn, .lock-mode-btn, .lock-save-btn, .lock-discard-btn, #sim-commit-btn, #sim-discard-btn, .sim-revert-chip-btn").forEach((el) => {
        el.disabled = true;
        el.title = STATIC_LOCK_TIP;
      });
    }
    updatePendingLockUI();

    function _curSubText(row, isOpp = false) {
      if (row.locked && row.locked_game_label) {
        return String(row.locked_game_label)
          .replace(/\s+vs\s+/i, " ")
          .replace(/\s+@\s+/i, " @")
          .slice(0, 11);
      }
      if (!isOpp && !row.locked && row.current_score != null) {
        const cut = row.win_opt_cutoff != null ? Number(row.win_opt_cutoff) : (row.ev_cutoff != null ? Number(row.ev_cutoff) : null);
        if (cut != null && Number.isFinite(cut)) {
          const diff = Number(row.current_score) - cut;
          return `${diff >= 0 ? "+" : ""}${diff.toFixed(1)} vs Cut`;
        }
      }
      return null;
    }

    function _evRangeSub(v) {
      if (!v || v === "—") return null;
      return /locked/i.test(String(v)) ? "Locked" : String(v);
    }

    function _curSubClass(row, isOpp = false) {
      if (isOpp || row.locked || row.current_score == null) return "";
      const cut = row.win_opt_cutoff != null ? Number(row.win_opt_cutoff) : (row.ev_cutoff != null ? Number(row.ev_cutoff) : null);
      if (cut == null || !Number.isFinite(cut)) return "";
      return Number(row.current_score) >= cut ? "pos" : "neg";
    }

    function buildLockDecisionCard(row, h, isOpp = false) {
      const card = document.createElement("div");
      card.className = `lock-card${row.sim_modified ? " st-tr-sim" : ""}${row._dirty ? (row._dirtySim ? " st-row-sim-dirty" : " st-row-dirty") : ""}`;
      if (row.player_id != null) card.dataset.pid = String(row.player_id);

      const head = document.createElement("div");
      head.className = "lock-card-head";

      const idBox = document.createElement("div");
      idBox.className = "lock-card-id";
      const nameRow = document.createElement("div");
      nameRow.className = "lock-card-name-row";
      nameRow.innerHTML = h.buildPlayerHtml(row, "player_name", false);
      idBox.appendChild(nameRow);

      const badges = document.createElement("div");
      badges.className = "lock-card-badges";
      if (row.slot) {
        const slotEl = document.createElement("span");
        slotEl.className = "st-slot-pill";
        slotEl.textContent = String(row.slot);
        badges.appendChild(slotEl);
      }
      if (isOpp ? row.lock_source : row.player_sub_badge) {
        badges.appendChild(h.buildBadge(row, isOpp ? "lock_source" : "player_sub_badge"));
      }
      if (!isOpp && row.call_display) {
        badges.appendChild(h.buildBadge(row, "call_display"));
      }
      if (!isOpp && row.win_prob_delta_pct != null && Number.isFinite(Number(row.win_prob_delta_pct))) {
        const dVal = Number(row.win_prob_delta_pct);
        const dSpan = document.createElement("span");
        dSpan.className = `badge ${dVal > 0 ? "badge-emerald" : (dVal < 0 ? "badge-rose" : "badge-slate")}`;
        dSpan.textContent = `${dVal > 0 ? "+" : ""}${dVal.toFixed(1)}% Win%`;
        badges.appendChild(dSpan);
      }
      idBox.appendChild(badges);
      head.appendChild(idBox);

      const toggleLbl = document.createElement("label");
      toggleLbl.className = `lock-card-toggle${row.locked ? " is-checked" : ""}${row.auto_locked || IS_STATIC ? " is-disabled" : ""}`;
      const cb = h.buildCheckbox(row, "locked", false);
      toggleLbl.appendChild(cb);
      const tTxt = document.createElement("span");
      tTxt.className = "lock-card-toggle-txt";
      tTxt.textContent = row.locked ? "Locked" : "Lock";
      toggleLbl.appendChild(tTxt);
      head.appendChild(toggleLbl);
      card.appendChild(head);

      const metrics = document.createElement("div");
      metrics.className = "lock-card-metrics";
      const curTxt = row.current_score != null ? Number(row.current_score).toFixed(1) : "—";
      const curSub = _curSubText(row, isOpp);
      const curSubCls = _curSubClass(row, isOpp);
      const evTxt = row.ev_total != null ? Number(row.ev_total).toFixed(1) : "—";
      const rngTxt = _evRangeSub(row.ev_range) || "";
      const m3Lbl = isOpp ? "Rem G" : "Win Cut";
      const m3Val = isOpp
        ? (row.rem_games != null ? String(row.rem_games) : "—")
        : (row.win_opt_cutoff != null ? Number(row.win_opt_cutoff).toFixed(1) : (row.ev_cutoff != null ? Number(row.ev_cutoff).toFixed(1) : "—"));
      const m3Sub = (!isOpp && row.ev_cutoff != null) ? `EV ${Number(row.ev_cutoff).toFixed(1)}` : "";
      const m4Lbl = "Next Pred";
      const m4Val = row.next_pred != null ? Number(row.next_pred).toFixed(1) : "—";
      const m4Sub = row.next_game && row.next_game !== "Week Complete" ? String(row.next_game) : "";

      metrics.innerHTML = `
        <div class="lock-card-m">
          <span class="lock-card-m-lbl">Cur</span>
          <span class="lock-card-m-val${row.current_score != null ? " kpi-cyan" : ""}">${h.escapeHtml(curTxt)}</span>
          ${curSub ? `<span class="lock-card-m-sub${curSubCls ? ` ${curSubCls}` : ""}">${h.escapeHtml(curSub)}</span>` : ""}
        </div>
        <div class="lock-card-m">
          <span class="lock-card-m-lbl">Slot EV</span>
          <span class="lock-card-m-val">${h.escapeHtml(evTxt)}</span>
          ${rngTxt ? `<span class="lock-card-m-sub">${h.escapeHtml(rngTxt)}</span>` : ""}
        </div>
        <div class="lock-card-m">
          <span class="lock-card-m-lbl">${h.escapeHtml(m3Lbl)}</span>
          <span class="lock-card-m-val">${h.escapeHtml(m3Val)}</span>
          ${m3Sub ? `<span class="lock-card-m-sub">${h.escapeHtml(m3Sub)}</span>` : ""}
        </div>
        <div class="lock-card-m">
          <span class="lock-card-m-lbl">${h.escapeHtml(m4Lbl)}</span>
          <span class="lock-card-m-val">${h.escapeHtml(m4Val)}</span>
          ${m4Sub ? `<span class="lock-card-m-sub">${h.escapeHtml(m4Sub)}</span>` : ""}
        </div>`;
      card.appendChild(metrics);

      const gameOpts = Array.isArray(row.game_options) ? row.game_options : [];
      const hasGameCtrl = gameOpts.length > 0 || Boolean(row.lock_game_value);
      const isIneligRow = (!row.locked && row.auto_locked && !hasGameCtrl)
        || (["BENCH", "NEW ADD", "OUT"].includes(row.lock_source) && !row.locked);

      if (isIneligRow) {
        const note = document.createElement("div");
        note.className = "lock-card-inelig";
        note.textContent = row.lock_ineligible_reason
          || (row.lock_source === "OUT" ? "Player is OUT — cannot lock" : "Bench / ineligible to lock prior games");
        card.appendChild(note);
      } else {
        const ctrls = document.createElement("div");
        ctrls.className = `lock-card-controls${hasGameCtrl ? "" : " single-ctrl"}`;
        const slotWrap = document.createElement("div");
        slotWrap.className = "lock-card-ctrl";
        slotWrap.innerHTML = `<span class="lock-card-ctrl-lbl">Lock Slot</span>`;
        slotWrap.appendChild(h.buildSelect(row, "locked_slot"));
        ctrls.appendChild(slotWrap);
        if (hasGameCtrl) {
          const gameWrap = document.createElement("div");
          gameWrap.className = "lock-card-ctrl";
          gameWrap.innerHTML = `<span class="lock-card-ctrl-lbl">Lock Game</span>`;
          gameWrap.appendChild(h.buildSelect(row, "lock_game_value"));
          ctrls.appendChild(gameWrap);
        }
        card.appendChild(ctrls);
      }

      const schedBox = document.createElement("div");
      schedBox.className = "lock-card-sched";
      schedBox.innerHTML = `<span class="lock-card-ctrl-lbl">Remaining Games</span>`;
      schedBox.appendChild(h.buildSchedule(row, "rem_schedule"));
      card.appendChild(schedBox);

      const hasDetails = Boolean(
        row.call_tooltip || row.slot_reason || row.next_min != null || row.vegas_total != null
        || row.player_age != null || row.avail_rate_pct != null || row.next_play_prob_pct != null
        || row.rem_schedule_tooltip
      );
      if (hasDetails) {
        const det = document.createElement("details");
        det.className = "lock-card-more";
        const sum = document.createElement("summary");
        sum.textContent = "Matchup & Slot Details";
        det.appendChild(sum);
        const body = document.createElement("div");
        body.className = "lock-card-more-body";
        const pills = [];
        if (row.next_min != null) pills.push(`<span class="st-slot-pill">Min ${Number(row.next_min).toFixed(1)}</span>`);
        if (row.vegas_total != null) pills.push(`<span class="st-slot-pill">O/U ${Number(row.vegas_total).toFixed(1)}</span>`);
        if (row.player_age != null) pills.push(`<span class="st-slot-pill">Age ${Number(row.player_age).toFixed(1)}</span>`);
        if (row.avail_rate_pct != null) pills.push(`<span class="st-slot-pill">Dur ${Number(row.avail_rate_pct).toFixed(0)}%</span>`);
        if (row.next_play_prob_pct != null) pills.push(`<span class="st-slot-pill">Play ${Number(row.next_play_prob_pct).toFixed(0)}%</span>`);
        if (row.ev_cutoff != null && !isOpp) pills.push(`<span class="st-slot-pill">EV Cut ${Number(row.ev_cutoff).toFixed(1)}</span>`);
        const lines = [];
        if (pills.length) lines.push(`<div class="lock-card-more-pills">${pills.join("")}</div>`);
        if (row.call_tooltip) lines.push(`<div>${h.escapeHtml(row.call_tooltip)}</div>`);
        else if (row.slot_reason) lines.push(`<div>${h.escapeHtml(row.slot_reason)}</div>`);
        if (row.rem_schedule_tooltip) lines.push(`<div class="muted">${h.escapeHtml(row.rem_schedule_tooltip)}</div>`);
        body.innerHTML = lines.join("");
        det.appendChild(body);
        card.appendChild(det);
      }

      return card;
    }

    const _lockRowAccent = (r, isOpp = false) => {
      if (r.locked) return "st-row-settled";
      if (["BENCH", "NEW ADD", "OUT"].includes(r.lock_source)) return "st-row-muted";
      if (!isOpp && r.status === "PLAYED_OPEN") {
        const call = String(r.call_display || "").toUpperCase();
        if (call.startsWith("LOCK")) return "st-row-call-lock";
        if (call.startsWith("PASS") || call.startsWith("SWAP")) return "st-row-call-pass";
      }
      return "";
    };

    const _lockGameTitleFn = (isOpp) => (row, curVal) => curVal
      ? `${isOpp ? "Opponent locked" : "Locked to"} ${row.locked_game_label || "Earlier Game"} (${row.locked_score} FPTS) — switch or reset to Latest`
      : (isOpp
        ? "Pick which completed game opponent locked this week (or Custom FPTS)"
        : "Pick an earlier completed game this week (or Custom FPTS) to lock instead of Sleeper's latest score");

    renderTable({
      container: "#gd-matrix-table",
      rows: myTableRows,
      ariaLabel: "Your Roster Lock-In Tracker and Decision Matrix",
      searchPlaceholder: "Search player, slot, call...",
      cardRenderer: (row, h) => buildLockDecisionCard(row, h, false),
      rowClassFn: (r) => _lockRowAccent(r, false),
      quickFilters: [
        { id: "all", label: "All", fn: () => true },
        { id: "actionable", label: "Actionable", fn: (r) => ["OPEN", "SIM", "SIM UNLOCK"].includes(r.lock_source) || (!r.locked && r.status === "PLAYED_OPEN") },
        { id: "locked", label: "Locked", fn: (r) => Boolean(r.locked) || ["SAVED", "AUTO", "SIM"].includes(r.lock_source) },
        { id: "upcoming", label: "Upcoming", fn: (r) => r.lock_source === "UPCOMING" },
        { id: "other", label: "Bench / Out", fn: (r) => ["BENCH", "NEW ADD", "OUT", "DONE"].includes(r.lock_source) },
      ],
      presets: [
        { label: "Lineup Order", key: "_origIdx", asc: true },
        { label: "Win% Δ", key: "win_prob_delta_pct", asc: false },
        { label: "Cur Score", key: "current_score", asc: false },
        { label: "Slot EV", key: "ev_total", asc: false },
        { label: "Games Left", key: "rem_games", asc: false },
      ],
      columns: [
        { key: "player_name", label: "Player", type: "player", teamKey: "team", injuryKey: "injury", slotTagKey: "slot", subBadgeKey: "player_sub_badge", pinned: true, minWidth: 144, idealWidth: 152, maxWidth: 220, help: "Player name, NBA team, injury pill, optimal slot & lock state" },
        { key: "call_display", label: "Call", type: "badge", tooltipKey: "call_tooltip", minWidth: 98, idealWidth: 104, maxWidth: 124, help: "LOCK → SLOT, PASS, KEEP (stay in starters), SWAP OUT (bench for better remaining EV), LOCKED, UPCOMING, or OUT. Hover/tap for slot breakdown." },
        { key: "win_prob_delta_pct", label: "Win% Δ", type: "pct", signed: true, decimals: 1, grad: "div", minWidth: 58, idealWidth: 62, maxWidth: 78, help: "Win probability change from locking current score vs waiting" },
        { key: "current_score", label: "Cur", type: "num", decimals: 1, grad: "seq", subFormat: (_, r) => _curSubText(r, false), subClassFn: (_, r) => _curSubClass(r, false), minWidth: 72, idealWidth: 76, maxWidth: 88, help: "Current Sleeper score eligible to lock (with margin vs cutoff below)" },
        { key: "win_opt_cutoff", label: "Win Cut", type: "num", decimals: 1, subKey: "ev_cutoff", subFormat: (v) => v != null ? `EV ${Number(v).toFixed(1)}` : null, minWidth: 66, idealWidth: 70, maxWidth: 84, help: "Matchup-aware cutoff maximizing H2H win probability (with pure EV cutoff below)" },
        { key: "ev_total", label: "Slot EV", type: "num", decimals: 1, grad: "seq", subKey: "ev_range", subFormat: _evRangeSub, minWidth: 66, idealWidth: 70, maxWidth: 86, help: "Expected weekly FPTS from this lineup slot (with 10th–90th range)" },
        { key: "locked", label: "Lock?", type: "checkbox", disabledKey: "auto_locked", disabledAll: IS_STATIC, disabledTooltip: IS_STATIC ? STATIC_LOCK_TIP : null, minWidth: 46, idealWidth: 48, maxWidth: 54, help: "Check if locked in Sleeper (in Simulate mode, previews impact without saving; AUTO rows locked by Sleeper rules)" },
        {
          key: "lock_controls",
          label: "Slot / Game",
          type: "lock_controls",
          sortable: false,
          minWidth: 158,
          idealWidth: 162,
          maxWidth: 178,
          slotCol: {
            key: "locked_slot",
            label: "Lock Slot",
            type: "select",
            optionsKey: "eligible_slots",
            autoLabelKey: "slot",
            disabledKey: "auto_locked",
            disabledAll: IS_STATIC,
            disabledTooltip: IS_STATIC ? STATIC_LOCK_TIP : null,
          },
          gameCol: {
            key: "lock_game_value",
            label: "Lock Game",
            type: "select",
            optionsKey: "game_options",
            autoTextKey: "lock_game_auto_label",
            disabledKey: "auto_locked",
            disabledAll: IS_STATIC,
            disabledTooltip: IS_STATIC ? STATIC_LOCK_TIP : null,
            titleFn: _lockGameTitleFn(false),
          },
          help: "Pin exact starting slot (top) and/or pick an earlier game score from this week (bottom)",
        },
        { key: "rem_schedule", label: "Remaining Games", type: "schedule", detailKey: "rem_games_detail", tooltipKey: "rem_schedule_tooltip", minWidth: 210, idealWidth: 212, maxWidth: 380, flex: 2.0, help: "Every remaining game this week with v6 EV, 68% range & DP cutoff. Hover/tap for minutes & Vegas O/U." },
        { key: "lock_source", label: "State", type: "badge", optional: true, help: "SIM / SIM UNLOCK = unsaved What-If change • DONE = finished week (swappable) • AUTO = week ended / earlier game locked • SAVED = persisted on disk • OPEN = playable" },
        { key: "ev_cutoff", label: "EV Cut", type: "num", decimals: 1, optional: true, help: "Minimum score to lock now for maximum expected weekly points" },
        { key: "next_game", label: "Next Game", type: "text", optional: true, help: "Next scheduled NBA game & opponent" },
        { key: "next_pred", label: "Next Pred", type: "num", decimals: 1, optional: true, grad: "seq", help: "v6 model projected FPTS for next game" },
        { key: "next_min", label: "Min", type: "num", decimals: 1, optional: true, grad: "seq", help: "v6.2 Stage-1 predicted minutes" },
        { key: "vegas_total", label: "O/U", type: "num", decimals: 1, optional: true, grad: "seq", help: "Vegas Over/Under game total" },
        { key: "player_age", label: "Age", type: "num", decimals: 1, optional: true, help: "Exact player age on next game date" },
        { key: "avail_rate_pct", label: "Dur%", type: "pct", decimals: 0, optional: true, help: "Multi-season Empirical-Bayes availability durability rate" },
        { key: "next_play_prob_pct", label: "Play%", type: "pct", decimals: 0, optional: true, help: "Player-specific next-game play probability (injury, age×B2B, durability, height/BMI, body part)" },
      ],
      onCheckboxChange: (row, checked, cbEl) => {
        const explicitUnlock = !checked && Boolean(row.detected_earlier_lock);
        const trEl = cbEl ? cbEl.closest("[data-pid]") : null;
        if (checked) {
          stageTableLockEdit("my", row, { checked: true, explicitUnlock: false }, trEl);
        } else {
          stageTableLockEdit(
            "my",
            row,
            { checked: false, explicitUnlock, slot: null, score: null, game_label: null, lock_game_value: "" },
            trEl
          );
        }
      },
      onSelectChange: (row, val, selEl, col) => {
        handleLockSelectChange("my", state.myRosterId, row, val, selEl, col);
      },
      legend: [
        ["Lock? / State", "SIM / SIM UNLOCK = unsaved What-If • SAVED = persisted on disk • DONE = finished week (swappable!) • AUTO = week over or earlier game locked • OPEN = live decision"],
        ["Slot / Game", "Pin a locked player to an exact slot (PG..UTIL) and/or pick an earlier game score from this week"],
        ["Cur / Win Cut", "Current score with colored margin vs Win%-optimal cutoff (and pure EV cutoff below Win Cut)"],
        ["Slot EV", "Expected weekly slot points (with 10th–90th range)"],
        ["Win% Δ", "Matchup Win% swing from locking immediately"],
      ],
      colorKey: "Emerald tint = LOCK call; Amber tint = PASS/SWAP; Blue → Emerald marks higher Cur/Pred; Emerald/Rose highlights Win% Δ; Blue = unsaved SIM; Green dropdown = pinned.",
    });

    if (data.opp) {
      renderTable({
        container: "#gd-opp-table",
        rows: oppTableRows,
        ariaLabel: "Opponent Lock-In Tracker",
        searchPlaceholder: "Filter opponent player...",
        cardRenderer: (row, h) => buildLockDecisionCard(row, h, true),
        rowClassFn: (r) => _lockRowAccent(r, true),
        quickFilters: [
          { id: "all", label: "All", fn: () => true },
          { id: "open", label: "Open", fn: (r) => ["OPEN", "SIM", "SIM UNLOCK"].includes(r.lock_source) || (!r.locked && r.status === "PLAYED_OPEN") },
          { id: "locked", label: "Locked", fn: (r) => Boolean(r.locked) || ["SAVED", "AUTO", "SIM"].includes(r.lock_source) },
          { id: "upcoming", label: "Upcoming", fn: (r) => r.lock_source === "UPCOMING" },
          { id: "other", label: "Bench / Out", fn: (r) => ["BENCH", "NEW ADD", "OUT", "DONE"].includes(r.lock_source) },
        ],
        presets: [
          { label: "Lineup Order", key: "_origIdx", asc: true },
          { label: "Cur Score", key: "current_score", asc: false },
          { label: "Slot EV", key: "ev_total", asc: false },
          { label: "Games Left", key: "rem_games", asc: false },
        ],
        columns: [
          { key: "player_name", label: "Opponent Player", type: "player", teamKey: "team", injuryKey: "injury", slotTagKey: "slot", subBadgeKey: "lock_source", pinned: true, minWidth: 162, idealWidth: 184, maxWidth: 250, help: "Opponent player, NBA team, injury pill, slot & lock state" },
          { key: "current_score", label: "Cur", type: "num", decimals: 1, grad: "seq", subFormat: (_, r) => _curSubText(r, true), minWidth: 66, idealWidth: 74, maxWidth: 90, help: "Opponent player's eligible current Sleeper score" },
          { key: "ev_total", label: "Slot EV", type: "num", decimals: 1, grad: "seq", subKey: "ev_range", subFormat: _evRangeSub, minWidth: 68, idealWidth: 80, maxWidth: 98, help: "Expected weekly FPTS (equals Cur once locked; 10th–90th range below)" },
          { key: "rem_games", label: "Rem G", type: "rank", grad: "seq", minWidth: 52, idealWidth: 58, maxWidth: 68, help: "Remaining NBA games left this scoring week" },
          { key: "locked", label: "Lock?", type: "checkbox", disabledKey: "auto_locked", disabledAll: IS_STATIC, disabledTooltip: IS_STATIC ? STATIC_LOCK_TIP : null, minWidth: 46, idealWidth: 48, maxWidth: 54, help: "Mark if opponent locked this player in Sleeper (in Simulate mode, previews impact without saving)" },
          {
            key: "lock_controls",
            label: "Slot / Game",
            type: "lock_controls",
            sortable: false,
            minWidth: 158,
            idealWidth: 162,
            maxWidth: 178,
            slotCol: {
              key: "locked_slot",
              label: "Lock Slot",
              type: "select",
              optionsKey: "eligible_slots",
              autoLabelKey: "slot",
              disabledKey: "auto_locked",
              disabledAll: IS_STATIC,
              disabledTooltip: IS_STATIC ? STATIC_LOCK_TIP : null,
            },
            gameCol: {
              key: "lock_game_value",
              label: "Lock Game",
              type: "select",
              optionsKey: "game_options",
              autoTextKey: "lock_game_auto_label",
              disabledKey: "auto_locked",
              disabledAll: IS_STATIC,
              disabledTooltip: IS_STATIC ? STATIC_LOCK_TIP : null,
              titleFn: _lockGameTitleFn(true),
            },
            help: "Select opponent's exact locked slot (top) and/or earlier game score (bottom)",
          },
          { key: "rem_schedule", label: "Remaining Games", type: "schedule", detailKey: "rem_games_detail", tooltipKey: "rem_schedule_tooltip", minWidth: 195, idealWidth: 230, maxWidth: 420, flex: 2.0, help: "Opponent remaining games with EV, 68% range & DP cutoff. Hover/tap for minutes & O/U." },
          { key: "lock_source", label: "State", type: "badge", optional: true, help: "SIM / SIM UNLOCK = unsaved What-If • DONE = finished week (opponent can still swap) • AUTO = detected lock • SAVED = marked by you • OPEN / UPCOMING = unlocked" },
          { key: "next_game", label: "Next Game", type: "text", optional: true, help: "Opponent player's next scheduled game" },
          { key: "next_pred", label: "Next Pred", type: "num", decimals: 1, optional: true, grad: "seq", help: "v6 projected FPTS in next game" },
        ],
        onCheckboxChange: (row, checked, cbEl) => {
          const explicitUnlock = !checked && Boolean(row.detected_earlier_lock);
          const trEl = cbEl ? cbEl.closest("[data-pid]") : null;
          if (checked) {
            stageTableLockEdit("opp", row, { checked: true, explicitUnlock: false }, trEl);
          } else {
            stageTableLockEdit(
              "opp",
              row,
              { checked: false, explicitUnlock, slot: null, score: null, game_label: null, lock_game_value: "" },
              trEl
            );
          }
        },
        onSelectChange: (row, val, selEl, col) => {
          handleLockSelectChange("opp", state.oppRosterId, row, val, selEl, col);
        },
        legend: [
          ["Lock? / Slot / Game (Opponent)", "Check when opponent locks a player, pick their slot and/or earlier game so remaining variance collapses to that exact score"],
        ],
        colorKey: "Blue → Emerald highlights higher Opponent Cur, Next Pred & Slot EV; Blue marks unsaved SIM rows.",
      });
    }

    _wireScoreboardScrollDock();
  }

  // ------------------------------------------------------------------ TAB 1B: LEAGUE MATCHUPS & COMPARE
  async function loadMatchups(force = false, opts = {}) {
    const key = `matchups:${state.leagueId}:${state.week}:${state.user}`;
    if (!force && state.cache[key]) {
      renderMatchups(state.cache[key]);
      return;
    }
    setSkeleton("matchups");
    const q = qs({ league_id: state.leagueId, week: state.week || null, user: state.user, slot_sims: state.simWorlds });
    const data = await apiGet(`/api/league/matchups?${q}`, opts);
    state.cache[key] = data;
    renderMatchups(data);
    if (data && data.cache_meta && data.cache_meta.needs_revalidate) {
      _triggerBackgroundRevalidate(
        { league_id: state.leagueId, week: state.week || null, user: state.user, slot_sims: state.simWorlds },
        async () => {
          delete state.cache[key];
          if (state.activeTab === "league" && state.leagueSub === "matchups") {
            await loadMatchups(true, { silent: true });
          }
        }
      );
    }
  }

  function renderTrajectoryBreakdown(containerId, traj) {
    const el = document.getElementById(containerId);
    if (!el || !traj || !Array.isArray(traj.points)) return;
    const legendHtml = `
      <div class="traj-legend">
        <span><b>Past days:</b> <code>Win X% · Δ ±Y%</code> = matchup Win% after that day &amp; that day's Win% shift</span>
        <span><b>Upcoming days:</b> <code>Proj X% · ±SD</code> = expected conditional Win% &amp; remaining margin uncertainty (pts SD)</span>
        <span><b>Projected Score row:</b> Team projected final totals after each day's shifts (<code>+pts/−pts</code>)</span>
        <span><b>Tags:</b> <span class="traj-side-you">(You)</span> / <span class="traj-side-opp">(Opp)</span> · 🔒 locked score (future days excluded)</span>
      </div>`;
    const dayCols = traj.points
      .filter((p) => p.phase === "past" || p.phase === "future")
      .map((p) => {
        const wpPct = (Number(p.win_prob || 0) * 100).toFixed(1);
        const headRight = p.phase === "past"
          ? `<span title="Cumulative matchup Win% after this day">Win <b>${wpPct}%</b></span> · <span class="${p.day_delta_pct >= 0 ? "kpi-pos" : "kpi-neg"}" title="How much this day's games shifted your Win%">Δ ${p.day_delta_pct >= 0 ? "+" : ""}${p.day_delta_pct}%</span>`
          : `<span title="Expected conditional Win% at end of this day">Proj <b>${wpPct}%</b></span> · <span class="muted" title="Remaining matchup point-margin uncertainty (SD pts) after this day">±${Number(p.remaining_sd || 0).toFixed(1)} SD</span>`;
        let projRow = "";
        if (p.proj_a != null && p.proj_b != null) {
          if (p.phase === "past") {
            const dA = Number(p.day_pts_a || 0);
            const dB = Number(p.day_pts_b || 0);
            const aSgn = dA >= 0 ? "+" : "";
            const bSgn = dB >= 0 ? "+" : "";
            const aCls = dA >= 0 ? "kpi-pos" : "kpi-neg";
            const bCls = dB >= 0 ? "kpi-neg" : "kpi-pos";
            projRow = `<div class="traj-proj-bar" title="Projected final week totals at end of ${escapeHtml(p.label)} (${escapeHtml(traj.team_a || "You")} ${aSgn}${dA.toFixed(1)}, ${escapeHtml(traj.team_b || "Opp")} ${bSgn}${dB.toFixed(1)})"><span>Proj <b>${Number(p.proj_a).toFixed(1)}</b> <span class="${aCls}">(${aSgn}${dA.toFixed(1)})</span> vs <b>${Number(p.proj_b).toFixed(1)}</b> <span class="${bCls}">(${bSgn}${dB.toFixed(1)})</span></span></div>`;
          } else {
            const mVal = Number(p.proj_margin || 0);
            const mCls = mVal >= 0 ? "kpi-pos" : "kpi-neg";
            projRow = `<div class="traj-proj-bar" title="Expected final week totals & projected margin"><span>Proj <b>${Number(p.proj_a).toFixed(1)}</b> vs <b>${Number(p.proj_b).toFixed(1)}</b> <span class="${mCls}">(${mVal >= 0 ? "+" : ""}${mVal.toFixed(1)})</span></span></div>`;
          }
        }
        const contribs = (p.contributors || []).slice(0, 4).map((c) => {
          const rowStyle = 'style="display:flex;justify-content:space-between;align-items:center;gap:6px;"';
          const isYou = Number(c.sign || 0) > 0;
          const sideShort = isYou ? "(You)" : "(Opp)";
          const sideCls = isYou ? "traj-side-you" : "traj-side-opp";
          const lockIcon = c.locked ? `<span title="Locked — later games excluded">🔒</span> ` : "";
          if (c.is_past) {
            const cls = c.win_pct_delta >= 0 ? "kpi-pos" : "kpi-neg";
            const sgn = c.win_pct_delta >= 0 ? "+" : "";
            return `<div class="traj-contrib" ${rowStyle} title="Actual ${c.actual} FPTS vs ~${c.baseline} baseline (${escapeHtml(c.side || "")})"><span>${lockIcon}${escapeHtml(c.player_name)} <span class="${sideCls}">${sideShort}</span> <span class="muted">(${c.actual})</span></span><b class="${cls}">${sgn}${Number(c.win_pct_delta || 0).toFixed(1)}%</b></div>`;
          }
          return `<div class="traj-contrib" ${rowStyle} title="Projected ${c.proj} FPTS · ${escapeHtml(c.label || "")} (${escapeHtml(c.side || "")})"><span>${escapeHtml(c.player_name)} <span class="${sideCls}">${sideShort}</span> <span class="muted">(${c.proj})</span></span><span class="badge badge-slate">±${Number(c.win_pct_swing || 0).toFixed(1)}%</span></div>`;
        }).join("");
        let otherHtml = "";
        if (p.other_players && p.other_players.count > 0) {
          const namesTip = escapeHtml((p.other_players.names || []).join(", "));
          if (p.phase === "past") {
            const od = Number(p.other_players.win_pct_delta || 0);
            const oCls = od >= 0 ? "kpi-pos" : "kpi-neg";
            otherHtml = `<div class="traj-other-row" title="${namesTip}"><span>All other players (${p.other_players.count})</span><b class="${oCls}">${od >= 0 ? "+" : ""}${od.toFixed(1)}%</b></div>`;
          } else {
            const os = Number(p.other_players.win_pct_swing || 0);
            otherHtml = `<div class="traj-other-row" title="${namesTip}"><span>All other players (${p.other_players.count})</span><span class="badge badge-slate">±${os.toFixed(1)}%</span></div>`;
          }
        }
        const snapBadge = p.phase === "past"
          ? (p.is_snapshot
            ? `<span class="pc-snap-tag is-frozen" title="Frozen daily snapshot (${escapeHtml(p.recorded_at_utc || "saved")})">Frozen</span>`
            : `<span class="pc-snap-tag is-est" title="Estimated retrospectively (no saved EOD snapshot yet)">Est.</span>`)
          : "";
        return `
          <div class="glass-card" style="padding:10px 12px;min-width:190px;flex:1 1 200px;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;font-size:12px;">
              <span style="display:inline-flex;align-items:center;gap:5px;"><b>${escapeHtml(p.label)}</b>${snapBadge}</span>
              <span style="white-space:nowrap;">${headRight}</span>
            </div>
            ${projRow}
            <div style="font-size:11px;display:flex;flex-direction:column;gap:3px;">${contribs || `<span class="muted">No games</span>`}${otherHtml}</div>
          </div>`;
      }).join("");
    el.innerHTML = `${legendHtml}<div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:8px;">${dayCols}</div>`;
  }

  function renderMatchups(data) {
    const view = document.getElementById("view-matchups");
    const teamsMap = data.teams || {};
    const matchups = Array.isArray(data.matchups) ? data.matchups : [];
    const leaderboard = Array.isArray(data.leaderboard) ? data.leaderboard : [];

    // Initialize comparison selection cleanly
    const validIds = new Set(Object.keys(teamsMap));
    state.compareRosterIds = (state.compareRosterIds || []).map(String).filter((id) => validIds.has(id));
    if (state.compareRosterIds.length < 2) {
      const def = [];
      if (data.my_roster_id != null && validIds.has(String(data.my_roster_id))) def.push(String(data.my_roster_id));
      if (data.opp_roster_id != null && validIds.has(String(data.opp_roster_id)) && !def.includes(String(data.opp_roster_id))) {
        def.push(String(data.opp_roster_id));
      }
      leaderboard.forEach((r) => {
        if (def.length < 2 && !def.includes(String(r.roster_id))) def.push(String(r.roster_id));
      });
      state.compareRosterIds = def;
    }

    const muCardsHtml = matchups.map((m, mIdx) => {
      const wpA = Number(m.win_prob_a || 0.5) * 100;
      const wpB = 100 - wpA;
      const loPct = Math.round(Number(m.win_prob_low_a || m.win_prob_a) * 100);
      const hiPct = Math.round(Number(m.win_prob_high_a || m.win_prob_a) * 100);
      const mSign = Number(m.margin_mean) >= 0 ? "+" : "";
      const barBg = `linear-gradient(90deg, rgba(49,207,142,0.88) 0%, rgba(56,189,248,0.88) ${Math.max(2, wpA - 6).toFixed(1)}%, rgba(245,158,11,0.52) ${wpA.toFixed(1)}%, rgba(251,113,133,0.78) ${Math.min(98, wpA + 6).toFixed(1)}%, rgba(251,113,133,0.88) 100%)`;
      return `
        <div class="mu-card is-clickable${m.is_my_matchup ? " is-mine" : ""}" data-mu-open-idx="${mIdx}" role="button" tabindex="0" aria-label="Open analytics for ${escapeHtml(m.team_a.display_name)} vs ${escapeHtml(m.team_b.display_name)}">
          <div class="mu-card-head">
            <span class="badge ${m.is_my_matchup ? "badge-cyan" : "badge-slate"}">${m.is_my_matchup ? `Your Matchup · #${m.matchup_id}` : `Matchup #${m.matchup_id}`}</span>
            <span class="badge badge-slate mono">${wpA.toFixed(1)}% vs ${wpB.toFixed(1)}% (${loPct}–${hiPct}%)</span>
          </div>
          <div class="mu-teams-row">
            <div class="mu-team-box">
              <div class="mu-team-name">${escapeHtml(m.team_a.display_name)} <span class="muted">(${escapeHtml(m.team_a.record)})</span></div>
              <div class="mu-team-ev">${Number(m.team_a.mean).toFixed(1)}</div>
              <div class="mu-team-sub">P10–90: ${Number(m.team_a.p10).toFixed(0)}–${Number(m.team_a.p90).toFixed(0)} · ${m.team_a.locked_count} locked · ${m.team_a.rem_games}g</div>
            </div>
            <div class="mu-vs">VS</div>
            <div class="mu-team-box right">
              <div class="mu-team-name">${escapeHtml(m.team_b.display_name)} <span class="muted">(${escapeHtml(m.team_b.record)})</span></div>
              <div class="mu-team-ev">${Number(m.team_b.mean).toFixed(1)}</div>
              <div class="mu-team-sub">P10–90: ${Number(m.team_b.p10).toFixed(0)}–${Number(m.team_b.p90).toFixed(0)} · ${m.team_b.locked_count} locked · ${m.team_b.rem_games}g</div>
            </div>
          </div>
          <div class="mu-prob-bar mu-prob-grad" style="background:${barBg};"><span class="mu-prob-marker" style="left:${wpA.toFixed(1)}%;" aria-hidden="true"></span></div>
          <div class="mu-card-foot">
            <span>Proj Margin: <b class="mono">${mSign}${Number(m.margin_mean).toFixed(1)}</b> (SD ±${Number(m.margin_sd).toFixed(1)})</span>
            <div style="display:flex;gap:6px;align-items:center;">
              <button type="button" class="btn btn-xs btn-primary open-mu-sheet-btn" data-mu-sheet-idx="${mIdx}">Analytics ↗</button>
              <button type="button" class="btn btn-xs btn-ghost inspect-mu-btn" data-mid="${m.matchup_id}" data-ra="${m.team_a.roster_id}" data-rb="${m.team_b.roster_id}">Compare</button>
            </div>
          </div>
        </div>`;
    }).join("");

    const muSelectOpts = matchups.map((m, idx) =>
      `<option value="${idx}">${m.is_my_matchup ? "★ " : ""}${escapeHtml(m.team_a.display_name)} vs ${escapeHtml(m.team_b.display_name)} (${(Number(m.win_prob_a || 0.5) * 100).toFixed(1)}%)</option>`
    ).join("");

    const mSub = ["scoreboard", "trajectory", "compare", "leaderboard"].includes(state.muSubTab) ? state.muSubTab : "scoreboard";

    view.innerHTML = `
      <div class="section-header" style="margin-bottom:8px;">
        <div>
          <div class="section-title">Week ${data.week} League Matchups</div>
          <div class="section-sub">Live correlated simulation across every roster factoring in saved locks &amp; remaining schedules</div>
        </div>
        <button type="button" class="btn btn-sm btn-primary" id="mu-open-recap-btn">Weekly Recap &amp; Top Players →</button>
      </div>

      <div class="gd-subdeck">
        <div class="subdeck-tabs-4" role="tablist" aria-label="League Matchups sections">
          <button type="button" role="tab" id="mu-tab-scoreboard" class="gd-subtab" data-mu-sub="scoreboard" aria-selected="${mSub === "scoreboard"}" tabindex="${mSub === "scoreboard" ? "0" : "-1"}">Scoreboard <span class="gd-tab-cnt muted">${matchups.length}</span></button>
          <button type="button" role="tab" id="mu-tab-trajectory" class="gd-subtab" data-mu-sub="trajectory" aria-selected="${mSub === "trajectory"}" tabindex="${mSub === "trajectory" ? "0" : "-1"}">Win% Swing</button>
          <button type="button" role="tab" id="mu-tab-compare" class="gd-subtab" data-mu-sub="compare" aria-selected="${mSub === "compare"}" tabindex="${mSub === "compare" ? "0" : "-1"}">Compare</button>
          <button type="button" role="tab" id="mu-tab-leaderboard" class="gd-subtab" data-mu-sub="leaderboard" aria-selected="${mSub === "leaderboard"}" tabindex="${mSub === "leaderboard" ? "0" : "-1"}">Standings</button>
        </div>

        <div role="tabpanel" id="mu-panel-scoreboard" class="subdeck-panel" aria-labelledby="mu-tab-scoreboard"${mSub === "scoreboard" ? "" : " hidden"}>
          <div class="matchups-grid">${muCardsHtml || `<div class="glass-card muted">No H2H pairings found for this week.</div>`}</div>
        </div>

        <div role="tabpanel" id="mu-panel-trajectory" class="subdeck-panel" aria-labelledby="mu-tab-trajectory"${mSub === "trajectory" ? "" : " hidden"}>
          ${matchups.length ? `
            <div class="section-header" style="margin-bottom:8px;">
              <div>
                <div class="section-title">Weekly Win% Trajectory &amp; Player Impact</div>
                <div class="section-sub">Day-by-day Win% swings, remaining variability decay (±SD), and top player contributors</div>
              </div>
              <select id="mu-traj-select" class="input-select" style="max-width:340px;">${muSelectOpts}</select>
            </div>
            <div class="chart-card" style="margin-bottom:0;">
              <div id="mu-traj-chart" class="chart-box"></div>
              <div id="mu-traj-breakdown"></div>
            </div>
          ` : `<div class="glass-card muted">No H2H pairings found for this week.</div>`}
        </div>

        <div role="tabpanel" id="mu-panel-compare" class="subdeck-panel" aria-labelledby="mu-tab-compare"${mSub === "compare" ? "" : " hidden"}>
          <div id="mu-compare-anchor" class="section-header" style="margin-bottom:8px;">
            <div>
              <div class="section-title">Multi-Team Comparison &amp; Per-Game EVs</div>
              <div class="section-sub">Select 2+ teams to compare distributions, Group #1 Win Odds &amp; player schedules</div>
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <button type="button" class="btn btn-xs" id="mu-preset-mine">🎯 My Matchup</button>
              <button type="button" class="btn btn-xs" id="mu-preset-top4">🔥 Top 4 Proj</button>
              <button type="button" class="btn btn-xs" id="mu-preset-all">🏟️ All (${leaderboard.length})</button>
            </div>
          </div>
          <div class="compare-bar">
            <div class="compare-pills-wrap" id="mu-team-pills"></div>
          </div>
          <div id="mu-cmp-summary"></div>
          <div class="chart-card"><div id="mu-cmp-chart" class="chart-box"></div></div>
          <div class="compare-rosters-grid" id="mu-cmp-rosters"></div>
        </div>

        <div role="tabpanel" id="mu-panel-leaderboard" class="subdeck-panel" aria-labelledby="mu-tab-leaderboard"${mSub === "leaderboard" ? "" : " hidden"}>
          <div class="section-header" style="margin-bottom:8px;">
            <div>
              <div class="section-title">Weekly Projection Leaderboard (Week ${data.week})</div>
              <div class="section-sub">Ranked by projected Week ${data.week} Lock-In total with H2H Win% &amp; All-Play Round-Robin Win%</div>
            </div>
          </div>
          <div id="mu-leaderboard-table"></div>
        </div>
      </div>
      ${renderMethodologyHtml("matchups")}
    `;

    const trajSel = document.getElementById("mu-traj-select");
    function renderSelectedTraj(idx) {
      const m = matchups[idx];
      if (m && m.win_trajectory) {
        Charts.plotWinTrajectory("mu-traj-chart", m.win_trajectory);
        renderTrajectoryBreakdown("mu-traj-breakdown", m.win_trajectory);
      }
    }
    if (trajSel && matchups.length) {
      if (mSub === "trajectory") renderSelectedTraj(0);
      trajSel.addEventListener("change", () => renderSelectedTraj(Number(trajSel.value)));
    }

    function renderCompareSection() {
      const selectedIds = state.compareRosterIds.filter((id) => validIds.has(id));
      const selectedTeams = selectedIds.map((id) => teamsMap[id]);

      // Team toggle pills
      const pillsWrap = document.getElementById("mu-team-pills");
      if (pillsWrap) {
        pillsWrap.innerHTML = leaderboard.map((r) => {
          const rid = String(r.roster_id);
          const active = selectedIds.includes(rid);
          return `<button class="team-toggle-pill${active ? " active" : ""}" data-rid="${rid}">${escapeHtml(r.display_name)} (${Number(r.mean).toFixed(1)})</button>`;
        }).join("");
        pillsWrap.querySelectorAll(".team-toggle-pill").forEach((btn) => {
          btn.addEventListener("click", () => {
            const rid = btn.dataset.rid;
            const cur = [...state.compareRosterIds];
            if (cur.includes(rid)) {
              if (cur.length <= 2) {
                showToast("Select at least 2 teams to compare.", false);
                return;
              }
              state.compareRosterIds = cur.filter((x) => x !== rid);
            } else {
              state.compareRosterIds = [...cur, rid];
            }
            renderCompareSection();
          });
        });
      }

      const sumEl = document.getElementById("mu-cmp-summary");
      if (sumEl && selectedTeams.length === 2) {
        const [ta, tb] = selectedTeams;
        const da = ta.draws_sample || [];
        const db = tb.draws_sample || [];
        const nS = Math.min(da.length, db.length);
        let wpA = 0.5, wpLo = 0.5, wpHi = 0.5, mSd = 15.0;
        if (nS > 0) {
          const diffs = [];
          let sumD = 0, sumD2 = 0, wins = 0;
          for (let i = 0; i < nS; i++) {
            const d = da[i] - db[i];
            diffs.push(d);
            sumD += d;
            sumD2 += d * d;
            if (d > 0) wins++;
          }
          const meanD = sumD / nS;
          mSd = Math.sqrt(Math.max(1, sumD2 / nS - meanD * meanD));
          const shift = 0.35 * mSd;
          wpA = (data.pairwise_win_prob?.[String(ta.roster_id)]?.[String(tb.roster_id)]) ?? (wins / nS);
          let wLo = 0, wHi = 0;
          for (let i = 0; i < nS; i++) {
            if (diffs[i] - shift > 0) wLo++;
            if (diffs[i] + shift > 0) wHi++;
          }
          wpLo = wLo / nS;
          wpHi = wHi / nS;
        }
        const marginVal = Number(ta.mean) - Number(tb.mean);
        const mCls = marginVal >= 0 ? "kpi-pos" : "kpi-neg";
        sumEl.innerHTML = `
          <div class="hero-grid">
            <div class="glass-card gauge-card" id="mu-cmp-gauge"></div>
            <div class="kpi-card">
              <div class="kpi-lbl">${escapeHtml(ta.display_name)} (${escapeHtml(ta.record)})</div>
              <div class="kpi-val kpi-cyan">${Number(ta.mean).toFixed(1)}</div>
              <div class="kpi-sub">10th–90th: ${Number(ta.p10).toFixed(0)}–${Number(ta.p90).toFixed(0)} (SD ${Number(ta.sd).toFixed(1)})</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-lbl">${escapeHtml(tb.display_name)} (${escapeHtml(tb.record)})</div>
              <div class="kpi-val">${Number(tb.mean).toFixed(1)}</div>
              <div class="kpi-sub">10th–90th: ${Number(tb.p10).toFixed(0)}–${Number(tb.p90).toFixed(0)} (SD ${Number(tb.sd).toFixed(1)})</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-lbl">Expected Margin</div>
              <div class="kpi-val ${mCls}">${marginVal >= 0 ? "+" : ""}${marginVal.toFixed(1)}</div>
              <div class="kpi-sub">${escapeHtml(ta.display_name)} minus ${escapeHtml(tb.display_name)}</div>
            </div>
          </div>`;
        Charts.renderWinGauge(
          "#mu-cmp-gauge",
          wpA,
          wpLo,
          wpHi,
          mSd,
          `${escapeHtml(ta.display_name)} vs ${escapeHtml(tb.display_name)}`
        );
      } else if (sumEl && selectedTeams.length >= 3) {
        // Compute correlated Group #1 Win Odds across selected teams
        const minLen = Math.min(...selectedTeams.map((t) => (t.draws_sample || []).length));
        const topCounts = new Array(selectedTeams.length).fill(0);
        if (minLen > 0) {
          for (let s = 0; s < minLen; s++) {
            let bestVal = -Infinity, bestIdx = 0;
            for (let k = 0; k < selectedTeams.length; k++) {
              const v = selectedTeams[k].draws_sample[s];
              if (v > bestVal) { bestVal = v; bestIdx = k; }
            }
            topCounts[bestIdx]++;
          }
        }
        sumEl.innerHTML = `
          <div class="kpi-grid">
            ${selectedTeams.map((t, k) => {
              const grpPct = minLen > 0 ? (topCounts[k] / minLen) * 100 : (100 / selectedTeams.length);
              return `
                <div class="kpi-card">
                  <div class="kpi-lbl">${escapeHtml(t.display_name)} (${escapeHtml(t.record)})</div>
                  <div class="kpi-val kpi-cyan">${Number(t.mean).toFixed(1)}</div>
                  <div class="kpi-sub">Group #1 Odds: <b>${grpPct.toFixed(1)}%</b> · P10–90: ${Number(t.p10).toFixed(0)}–${Number(t.p90).toFixed(0)}</div>
                </div>`;
            }).join("")}
          </div>`;
      }

      Charts.plotMultiTeamDist("mu-cmp-chart", selectedTeams);

      // Per-team roster tables showing every player's EV, Range & full Remaining Schedule
      const rostersWrap = document.getElementById("mu-cmp-rosters");
      if (rostersWrap) {
        rostersWrap.innerHTML = selectedTeams.map((t) => `
          <div class="compare-roster-card">
            <div class="section-header" style="margin-bottom:2px;">
              <div>
                <div class="section-title">${escapeHtml(t.display_name)} Roster &amp; Per-Game EVs</div>
                <div class="section-sub">Proj <b>${Number(t.mean).toFixed(1)}</b> (P10–90 ${Number(t.p10).toFixed(0)}–${Number(t.p90).toFixed(0)}) • ${t.locked_count} locked · ${t.rem_games} rem games</div>
              </div>
            </div>
            <div id="mu-roster-tbl-${t.roster_id}"></div>
          </div>`).join("");

        selectedTeams.forEach((t) => {
          renderTable({
            container: `#mu-roster-tbl-${t.roster_id}`,
            rows: t.roster_rows || [],
            searchable: false,
            columns: [
              { key: "slot", label: "Slot", type: "badge", help: "Optimal weekly lineup slot (or BN/IR)" },
              { key: "lock_source", label: "State", type: "badge", help: "AUTO / SAVED = locked • OPEN = played & open • UPCOMING = scheduled" },
              { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true, help: "Player name & NBA team" },
              { key: "current_score", label: "Cur", type: "num", decimals: 1, grad: "seq", help: "Eligible current Sleeper score (or locked points)" },
              { key: "ev_total", label: "Slot EV", type: "num", decimals: 1, grad: "seq", help: "Projected weekly Lock-In FPTS from this slot" },
              { key: "ev_range", label: "Range", type: "code", help: "10th–90th percentile weekly outcome range" },
              { key: "ev_cutoff", label: "EV Cut", type: "num", decimals: 1, optional: true, help: "Skew DP threshold to lock current/next score" },
              { key: "rem_games", label: "G", type: "rank", grad: "seq", help: "Remaining NBA games left this scoring week" },
              { key: "rem_schedule", label: "Remaining Games", type: "schedule", detailKey: "rem_games_detail", tooltipKey: "rem_schedule_tooltip", help: "Every remaining game with v6 EV, 68% range & DP cutoff. Hover for minutes & O/U." },
            ],
            legend: [
              ["Slot EV & Range", "Expected weekly Lock-In points and 10th–90th percentile outcome range"],
              ["Remaining Schedule", "Shows each remaining NBA game this week with projected EV, 68% range, and DP Lock Cut"],
            ],
            colorKey: "Blue → Emerald marks higher Cur, Slot EV & remaining games.",
          });
        });
      }
    }

    const activateMuSub = wireSubDeck(view, "data-mu-sub", "mu-panel-", "muSubTab", (sub) => {
      if (sub === "trajectory" && trajSel && matchups.length) {
        renderSelectedTraj(Number(trajSel.value) || 0);
      } else if (sub === "compare") {
        renderCompareSection();
      }
    });

    if (mSub === "compare") {
      renderCompareSection();
    }

    const openLeagueMuSheet = (idx) => {
      const m = matchups[idx];
      if (!m) return;
      _openMatchupAnalyticsSheet({
        kind: "league",
        week: data.week,
        matchup: m,
        allMatchups: matchups,
        teamsMap,
        activeIdx: idx,
      });
    };
    view.querySelectorAll(".open-mu-sheet-btn").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        openLeagueMuSheet(Number(btn.dataset.muSheetIdx));
      });
    });
    view.querySelectorAll(".mu-card[data-mu-open-idx]").forEach((card) => {
      card.addEventListener("click", (ev) => {
        if (ev.target instanceof Element && ev.target.closest("button, a")) return;
        openLeagueMuSheet(Number(card.dataset.muOpenIdx));
      });
      card.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          openLeagueMuSheet(Number(card.dataset.muOpenIdx));
        }
      });
    });
    view.querySelectorAll(".inspect-mu-btn").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.compareRosterIds = [String(btn.dataset.ra), String(btn.dataset.rb)];
        activateMuSub("compare");
        const anchor = document.getElementById("mu-tab-compare");
        if (anchor) anchor.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });

    const pMine = document.getElementById("mu-preset-mine");
    if (pMine) {
      pMine.addEventListener("click", () => {
        const def = [];
        if (data.my_roster_id != null && validIds.has(String(data.my_roster_id))) def.push(String(data.my_roster_id));
        if (data.opp_roster_id != null && validIds.has(String(data.opp_roster_id)) && !def.includes(String(data.opp_roster_id))) {
          def.push(String(data.opp_roster_id));
        }
        if (def.length >= 2) {
          state.compareRosterIds = def;
          renderCompareSection();
        }
      });
    }
    const pTop4 = document.getElementById("mu-preset-top4");
    if (pTop4) {
      pTop4.addEventListener("click", () => {
        state.compareRosterIds = leaderboard.slice(0, 4).map((r) => String(r.roster_id));
        renderCompareSection();
      });
    }
    const pAll = document.getElementById("mu-preset-all");
    if (pAll) {
      pAll.addEventListener("click", () => {
        state.compareRosterIds = leaderboard.map((r) => String(r.roster_id));
        renderCompareSection();
      });
    }

    renderTable({
      container: "#mu-leaderboard-table",
      rows: leaderboard,
      searchable: false,
      defaultSort: { key: "rank", asc: true },
      columns: [
        { key: "rank", label: "#", type: "rank", help: "Projected Week rank by expected FPTS" },
        { key: "display_name", label: "Team", type: "player", pinned: true, help: "League manager & team" },
        { key: "record", label: "Rec", type: "code", sortType: "record", help: "Season W-L record" },
        { key: "opp_name", label: "Opponent", type: "text", help: "Week opponent" },
        { key: "h2h_win_pct", label: "H2H Win%", type: "pct", decimals: 1, grad: "seq", help: "Simulated H2H win probability this week" },
        { key: "allplay_win_pct", label: "All-Play%", type: "pct", decimals: 1, grad: "seq", help: "Average win% against every other team this week" },
        { key: "mean", label: "Proj EV", type: "num", decimals: 1, grad: "seq", help: "Projected Week Lock-In FPTS total" },
        { key: "p10", label: "Floor P10", type: "num", decimals: 1, grad: "seq", help: "10th percentile downside total" },
        { key: "p90", label: "Ceil P90", type: "num", decimals: 1, grad: "seq", help: "90th percentile upside total" },
        { key: "sd", label: "SD", type: "num", decimals: 1, grad: "rev", help: "Remaining weekly standard deviation" },
        { key: "locked_count", label: "Locked", type: "rank", grad: "seq", help: "Number of locked starters" },
        { key: "rem_games", label: "Rem G", type: "rank", grad: "seq", help: "Total remaining starter games" },
      ],
      legend: [
        ["H2H Win% vs All-Play%", "Matchup win odds against scheduled opponent vs average win% against all 9 other league teams this week"],
      ],
      colorKey: "Blue → Emerald highlights higher Win%, Proj EV, Floor & Ceiling; lower remaining SD.",
    });

    const openRecapBtn = document.getElementById("mu-open-recap-btn");
    if (openRecapBtn) {
      openRecapBtn.addEventListener("click", () => switchTab("recap"));
    }
  }

  // ------------------------------------------------------------------ TAB: WEEKLY RECAP & TOP PLAYERS
  async function loadRecap(force = false, opts = {}) {
    const view = document.getElementById("view-recap");
    if (!view) return;
    const reqWeek = state.recapWeek != null ? Number(state.recapWeek) : (state.week ? Number(state.week) : null);
    const key = `recap:${state.leagueId}:${reqWeek || "live"}`;
    if (!force && state.cache[key]) {
      renderRecap(state.cache[key]);
      return;
    }
    view.innerHTML = `<div class="glass-card muted" style="padding:20px;text-align:center;">Loading Week ${reqWeek || ""} recap &amp; top players...</div>`;
    const q = qs({ league_id: state.leagueId, week: reqWeek || null, user: state.user });
    const data = await apiGet(`/api/league/recap?${q}`, opts);
    state.cache[key] = data;
    renderRecap(data);
  }

  function renderRecap(data) {
    const view = document.getElementById("view-recap");
    if (!view || !data) return;

    const wk = Number(data.week || 1);
    const liveWk = Number(data.live_week || wk);
    const isFinal = Boolean(data.is_final);
    const availWeeks = Array.isArray(data.available_weeks) && data.available_weeks.length
      ? data.available_weeks
      : [wk];
    const sum = data.summary || {};
    const awards = data.awards || {};
    const spotlights = Array.isArray(awards.player_spotlights) ? awards.player_spotlights : [];
    const teamAwards = Array.isArray(awards.team_awards) ? awards.team_awards : [];
    const sb = data.player_scoreboard || {};
    const matchups = Array.isArray(data.matchups) ? data.matchups : [];
    const teamRecap = Array.isArray(data.team_recap) ? data.team_recap : [];
    const sh = data.season_highs || {};

    const rSub = ["awards", "players", "teams"].includes(state.recapSubTab) ? state.recapSubTab : "awards";
    const lastFinalWk = liveWk > 1 ? liveWk - 1 : 1;

    const weekOpts = [...availWeeks].reverse().map((w) => {
      const lbl = w === liveWk ? `Week ${w} · Live` : `Week ${w} · Final`;
      return `<option value="${w}"${Number(w) === wk ? " selected" : ""}>${lbl}</option>`;
    }).join("");

    const kpiHtml = `
      <div class="rc-kpi-grid">
        <div class="rc-kpi-card">
          <div class="rc-kpi-lbl">League Avg</div>
          <div class="rc-kpi-val">${Number(sum.league_avg || 0).toFixed(1)}</div>
          <div class="rc-kpi-sub">${isFinal ? "Final week avg" : "Live pace avg"} · ${Number(sum.total_players_scored || 0)} players</div>
        </div>
        <div class="rc-kpi-card">
          <div class="rc-kpi-lbl">High Team</div>
          <div class="rc-kpi-val kpi-pos">${Number(sum.high_team_pts || 0).toFixed(1)}</div>
          <div class="rc-kpi-sub">${escapeHtml(sum.high_team_name || "—")}</div>
        </div>
        <div class="rc-kpi-card">
          <div class="rc-kpi-lbl">Top NBA FPTS</div>
          <div class="rc-kpi-val kpi-cyan">${Number(sum.top_fpts_val || 0).toFixed(1)}</div>
          <div class="rc-kpi-sub">${escapeHtml(sum.top_fpts_name || "—")}</div>
        </div>
        <div class="rc-kpi-card">
          <div class="rc-kpi-lbl">Top Locked</div>
          <div class="rc-kpi-val kpi-pos">${Number(sum.top_locked_val || 0).toFixed(1)}</div>
          <div class="rc-kpi-sub">${escapeHtml(sum.top_locked_name || "—")}</div>
        </div>
      </div>`;

    const spotlightsHtml = spotlights.length
      ? spotlights.map((a) => {
          const tc = getNbaTeamStyle(a.team || "");
          return `
            <article class="rc-spotlight-card tone-${escapeHtml(a.tone || "cyan")}">
              <div class="rc-spotlight-stripe" style="background:${escapeHtml(tc.bg)};"></div>
              <div class="rc-spotlight-top">
                <span class="rc-spotlight-tag">${escapeHtml(a.emoji || "")} ${escapeHtml(a.title || "")}</span>
                <span class="rc-spotlight-metric">${escapeHtml(a.metric || "")}</span>
              </div>
              <div class="rc-spotlight-body">
                ${renderPlayerPortrait(a.player_id || "", a.winner || "", a.team || "", { variant: "bench", eager: false })}
                <div class="rc-spotlight-info">
                  <div class="rc-spotlight-name">${escapeHtml(a.winner || "—")}</div>
                  <div class="rc-spotlight-sub">${escapeHtml(a.metric_sub || "")}</div>
                  <div class="rc-spotlight-desc">${escapeHtml(a.subtitle || "")}</div>
                </div>
              </div>
            </article>`;
        }).join("")
      : `<div class="glass-card muted">No player boxscores found for Week ${wk}.</div>`;

    const teamAwardsHtml = teamAwards.length
      ? teamAwards.map((a) => {
          const mgr = a.manager || "";
          return `
            <button type="button" class="rc-award-card tone-${escapeHtml(a.tone || "cyan")}" data-rc-mgr="${escapeHtml(mgr)}">
              <div class="rc-award-top">
                <span class="rc-award-lbl">${escapeHtml(a.emoji || "")} ${escapeHtml(a.title || "")}</span>
                <span class="rc-award-val">${escapeHtml(a.metric || "")}</span>
              </div>
              <div class="rc-award-winner">${escapeHtml(a.winner || "—")}</div>
              <div class="rc-award-sub">${escapeHtml(a.metric_sub || a.subtitle || "")}</div>
            </button>`;
        }).join("")
      : `<div class="glass-card muted">No team awards available for Week ${wk}.</div>`;

    const matchupsHtml = matchups.length
      ? matchups.map((m) => {
          const ta = m.team_a || {};
          const tb = m.team_b || {};
          const aWin = ta.result === "W" || (!m.is_final && Number(ta.points || 0) > Number(tb.points || 0));
          const bWin = tb.result === "W" || (!m.is_final && Number(tb.points || 0) > Number(ta.points || 0));
          const tagHtml = (m.tags || []).map((t) => {
            const cls = t === "Nail-Biter" ? "badge-amber" : (t === "Blowout" ? "badge-rose" : "badge-cyan");
            return `<span class="badge ${cls}">${escapeHtml(t)}</span>`;
          }).join("");
          return `
            <div class="rc-mu-card">
              <div class="rc-mu-row">
                <div class="rc-mu-team${aWin ? " is-win" : ""}">
                  <button type="button" class="btn-link rc-mu-name" style="background:none;border:none;padding:0;text-align:left;cursor:pointer;" data-rc-mgr="${escapeHtml(ta.manager || "")}">${escapeHtml(ta.manager || "")}</button>
                  <div class="rc-mu-pts">${Number(ta.points || 0).toFixed(1)}</div>
                  <div class="rc-mu-top">Top: ${escapeHtml(ta.top_player_name || "—")}${ta.top_player_fpts != null ? ` (${Number(ta.top_player_fpts).toFixed(1)})` : ""}</div>
                </div>
                <div class="rc-mu-mid">${m.is_final ? "FINAL" : "LIVE"}<br/>±${Number(m.margin || 0).toFixed(1)}</div>
                <div class="rc-mu-team right${bWin ? " is-win" : ""}">
                  <button type="button" class="btn-link rc-mu-name" style="background:none;border:none;padding:0;text-align:right;cursor:pointer;" data-rc-mgr="${escapeHtml(tb.manager || "")}">${escapeHtml(tb.manager || "")}</button>
                  <div class="rc-mu-pts">${Number(tb.points || 0).toFixed(1)}</div>
                  <div class="rc-mu-top">Top: ${escapeHtml(tb.top_player_name || "—")}${tb.top_player_fpts != null ? ` (${Number(tb.top_player_fpts).toFixed(1)})` : ""}</div>
                </div>
              </div>
              ${tagHtml ? `<div class="rc-mu-tags">${tagHtml}</div>` : ""}
            </div>`;
        }).join("")
      : `<div class="glass-card muted">No H2H pairings found for Week ${wk}.</div>`;

    view.innerHTML = `
      <div class="rc-head">
        <div>
          <div class="rc-head-title">
            <div class="section-title">Week ${wk} Recap &amp; Top Players</div>
            <span class="rc-status-pill${isFinal ? " is-final" : ""}">${isFinal ? "FINAL RECAP" : "LIVE SO FAR"}</span>
          </div>
          <div class="section-sub">${escapeHtml(data.week_start || "")} to ${escapeHtml(data.week_end || "")} • Dynamic league scoring &amp; Lock-In awards</div>
        </div>
        <div class="rc-week-bar">
          <button type="button" class="rc-chip${wk === liveWk ? " active" : ""}" id="rc-jump-live">Wk ${liveWk} Live</button>
          ${liveWk > 1 ? `<button type="button" class="rc-chip${wk === lastFinalWk ? " active" : ""}" id="rc-jump-prev">Wk ${lastFinalWk} Final</button>` : ""}
          <select id="rc-week-select" class="input-select" aria-label="Choose recap week">${weekOpts}</select>
          <button type="button" class="btn btn-sm btn-ghost" id="rc-copy-btn">Copy Recap</button>
        </div>
      </div>

      <div class="rc-subtabs" role="tablist" aria-label="Weekly Recap sections">
        <button type="button" role="tab" id="rc-tab-awards" class="rc-subtab" data-rc-sub="awards" aria-selected="${rSub === "awards"}" tabindex="${rSub === "awards" ? "0" : "-1"}">Recap &amp; Awards</button>
        <button type="button" role="tab" id="rc-tab-players" class="rc-subtab" data-rc-sub="players" aria-selected="${rSub === "players"}" tabindex="${rSub === "players" ? "0" : "-1"}">Top Players</button>
        <button type="button" role="tab" id="rc-tab-teams" class="rc-subtab" data-rc-sub="teams" aria-selected="${rSub === "teams"}" tabindex="${rSub === "teams" ? "0" : "-1"}">Team Grades</button>
      </div>

      <div role="tabpanel" id="rc-panel-awards" aria-labelledby="rc-tab-awards"${rSub === "awards" ? "" : " hidden"}>
        ${kpiHtml}
        <div class="rc-sec-hdr"><div class="rc-sec-title">Player Spotlights</div><span class="muted" style="font-size:11.5px;">Best, locked, most improved, bust &amp; bench gems</span></div>
        <div class="rc-spotlight-grid">${spotlightsHtml}</div>
        <div class="rc-sec-hdr"><div class="rc-sec-title">Team Awards &amp; Superlatives</div><span class="muted" style="font-size:11.5px;">Tap a manager for full history dossier</span></div>
        <div class="rc-awards-grid">${teamAwardsHtml}</div>
        <div class="rc-sec-hdr"><div class="rc-sec-title">Matchup Results</div><span class="muted" style="font-size:11.5px;">${isFinal ? "Final H2H box" : "Current live scores"}</span></div>
        <div class="rc-matchups-grid">${matchupsHtml}</div>
      </div>

      <div role="tabpanel" id="rc-panel-players" aria-labelledby="rc-tab-players"${rSub === "players" ? "" : " hidden"}>
        <div class="rc-filter-bar">
          <div class="rc-chip-row" role="group" aria-label="Scoreboard timeframe">
            <button type="button" class="rc-chip${state.recapPlayerScope === "week" ? " active" : ""}" data-rc-scope="week">This Week (Wk ${wk})</button>
            <button type="button" class="rc-chip${state.recapPlayerScope === "season" ? " active" : ""}" data-rc-scope="season">Season Highs (Wks 1–${liveWk})</button>
          </div>
          <div class="rc-chip-row" id="rc-owner-filter-row"${state.recapPlayerScope === "week" && state.recapPlayerBoard === "top_fpts" ? "" : " hidden"}>
            <button type="button" class="rc-chip${state.recapOwnerFilter === "all" ? " active" : ""}" data-rc-own="all">All NBA</button>
            <button type="button" class="rc-chip${state.recapOwnerFilter === "rostered" ? " active" : ""}" data-rc-own="rostered">Rostered</button>
            <button type="button" class="rc-chip${state.recapOwnerFilter === "fa" ? " active" : ""}" data-rc-own="fa">Free Agents</button>
          </div>
        </div>
        <div class="rc-chip-row" id="rc-board-chips" style="margin-bottom:12px;"></div>
        <div id="rc-podium" class="rc-podium-grid"></div>
        <div id="rc-player-table"></div>
      </div>

      <div role="tabpanel" id="rc-panel-teams" aria-labelledby="rc-tab-teams"${rSub === "teams" ? "" : " hidden"}>
        <div class="section-header" style="margin-bottom:8px;">
          <div>
            <div class="section-title">Week ${wk} Team Grades &amp; Lock Efficiency</div>
            <div class="section-sub">Ranked by weekly Lock-In total with All-Play%, Δ vs prior week, Starter Timing Oracle &amp; Capture%</div>
          </div>
        </div>
        <div id="rc-team-table"></div>
      </div>

      ${renderMethodologyHtml("recap")}
    `;

    function renderPlayerBoard() {
      const scope = state.recapPlayerScope === "season" ? "season" : "week";
      const weekBoards = [
        ["top_fpts", "👑 Highest FPTS"],
        ["top_locked", "🔒 Highest Locked"],
        ["most_improved", "📈 Most Improved"],
        ["worst_starters", "📉 Biggest Busts"],
        ["bench_and_fa", "🪑 Bench & FA"],
      ];
      const seasonBoards = [
        ["season_games", "👑 Season Top Games"],
        ["season_locked", "🔒 Season Top Locks"],
        ["season_teams", "🏆 Season Top Teams"],
      ];
      const boards = scope === "season" ? seasonBoards : weekBoards;
      let activeBoard = state.recapPlayerBoard;
      if (!boards.some(([id]) => id === activeBoard)) {
        activeBoard = boards[0][0];
        state.recapPlayerBoard = activeBoard;
      }

      const ownRow = document.getElementById("rc-owner-filter-row");
      if (ownRow) ownRow.hidden = !(scope === "week" && activeBoard === "top_fpts");

      const chipsEl = document.getElementById("rc-board-chips");
      if (chipsEl) {
        chipsEl.innerHTML = boards.map(([id, lbl]) =>
          `<button type="button" class="rc-chip${id === activeBoard ? " active" : ""}" data-rc-board="${id}">${lbl}</button>`
        ).join("");
        chipsEl.querySelectorAll("[data-rc-board]").forEach((btn) => {
          btn.addEventListener("click", () => {
            state.recapPlayerBoard = btn.dataset.rcBoard;
            renderPlayerBoard();
          });
        });
      }

      let rows = [];
      let podiumHtml = "";
      let columns = [];
      let defaultSort = { key: "rank", asc: true };

      if (scope === "week") {
        if (activeBoard === "top_fpts") {
          const raw = Array.isArray(sb.top_fpts) ? sb.top_fpts : [];
          rows = raw.filter((r) => {
            if (state.recapOwnerFilter === "rostered") return r.roster_status !== "FA";
            if (state.recapOwnerFilter === "fa") return r.roster_status === "FA";
            return true;
          }).map((r, idx) => ({ ...r, rank: idx + 1 }));
          podiumHtml = rows.slice(0, 3).map((r, i) => `
            <div class="rc-podium-card rank-${i + 1}">
              <span class="rc-podium-rank">#${i + 1}</span>
              ${renderPlayerPortrait(r.player_id, r.player_name, r.team, { variant: "bench" })}
              <div class="rc-podium-info">
                <div class="rc-podium-name">${escapeHtml(r.player_name)}</div>
                <div class="rc-podium-score">${Number(r.peak_fpts || 0).toFixed(1)}</div>
                <div class="rc-podium-meta">${escapeHtml(r.peak_line || r.peak_opp || "")}</div>
                <div class="rc-podium-meta muted">${escapeHtml(r.owner || "FA")} · ${escapeHtml(r.lock_state || "")}</div>
              </div>
            </div>`).join("");
          columns = [
            { key: "rank", label: "#", type: "rank" },
            { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true },
            { key: "owner", label: "Owner", type: "text" },
            { key: "lock_state", label: "State", type: "badge" },
            { key: "peak_fpts", label: "Peak FPTS", type: "num", decimals: 1, grad: "seq" },
            { key: "locked_fpts", label: "Locked", type: "num", decimals: 1, grad: "seq" },
            { key: "season_avg", label: "Szn Avg", type: "num", decimals: 1 },
            { key: "delta_vs_avg", label: "±Avg", type: "num", decimals: 1, signed: true, grad: "div" },
            { key: "peak_line", label: "Stat Line", type: "code" },
            { key: "games_played", label: "G", type: "rank" },
          ];
        } else if (activeBoard === "top_locked") {
          rows = Array.isArray(sb.top_locked) ? sb.top_locked : [];
          podiumHtml = rows.slice(0, 3).map((r, i) => `
            <div class="rc-podium-card rank-${i + 1}">
              <span class="rc-podium-rank">#${i + 1}</span>
              ${renderPlayerPortrait(r.player_id, r.player_name, r.team, { variant: "bench" })}
              <div class="rc-podium-info">
                <div class="rc-podium-name">${escapeHtml(r.player_name)}</div>
                <div class="rc-podium-score">${Number(r.locked_fpts || 0).toFixed(1)}</div>
                <div class="rc-podium-meta">${escapeHtml(r.owner || "")} · ${escapeHtml(r.slot || "")}</div>
                <div class="rc-podium-meta muted">${escapeHtml(r.lock_state || "")}${r.pts_left > 0 ? ` · Left ${Number(r.pts_left).toFixed(1)}` : " · Peak hit!"}</div>
              </div>
            </div>`).join("");
          columns = [
            { key: "rank", label: "#", type: "rank" },
            { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true },
            { key: "owner", label: "Manager", type: "text" },
            { key: "slot", label: "Slot", type: "badge" },
            { key: "lock_state", label: "State", type: "badge" },
            { key: "locked_fpts", label: "Locked FPTS", type: "num", decimals: 1, grad: "seq" },
            { key: "peak_fpts", label: "Peak", type: "num", decimals: 1, grad: "seq" },
            { key: "pts_left", label: "Left", type: "num", decimals: 1, grad: "rev" },
            { key: "season_avg", label: "Szn Avg", type: "num", decimals: 1 },
          ];
        } else if (activeBoard === "most_improved") {
          rows = Array.isArray(sb.most_improved) ? sb.most_improved : [];
          podiumHtml = rows.slice(0, 3).map((r, i) => `
            <div class="rc-podium-card rank-${i + 1}">
              <span class="rc-podium-rank">#${i + 1}</span>
              ${renderPlayerPortrait(r.player_id, r.player_name, r.team, { variant: "bench" })}
              <div class="rc-podium-info">
                <div class="rc-podium-name">${escapeHtml(r.player_name)}</div>
                <div class="rc-podium-score">+${Number(r.delta_vs_avg || 0).toFixed(1)}</div>
                <div class="rc-podium-meta">${Number(r.peak_fpts || 0).toFixed(1)} vs ${Number(r.season_avg || 0).toFixed(1)} avg</div>
                <div class="rc-podium-meta muted">${escapeHtml(r.owner || "FA")} · ${escapeHtml(r.peak_line || "")}</div>
              </div>
            </div>`).join("");
          columns = [
            { key: "rank", label: "#", type: "rank" },
            { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true },
            { key: "owner", label: "Owner", type: "text" },
            { key: "delta_vs_avg", label: "Spike", type: "num", decimals: 1, signed: true, grad: "seq" },
            { key: "peak_fpts", label: "Peak FPTS", type: "num", decimals: 1, grad: "seq" },
            { key: "season_avg", label: "Prior Avg", type: "num", decimals: 1 },
            { key: "pct_vs_avg", label: "% Lift", type: "pct", decimals: 0 },
            { key: "peak_line", label: "Stat Line", type: "code" },
          ];
        } else if (activeBoard === "worst_starters") {
          rows = (Array.isArray(sb.worst_starters) ? sb.worst_starters : []).map((r) => ({
            ...r,
            bust_label: r.bust_type === "MISSED_SPIKE" ? "Missed Spike" : "Cold Week",
          }));
          podiumHtml = rows.slice(0, 3).map((r, i) => `
            <div class="rc-podium-card rank-${i + 1} is-bust">
              <span class="rc-podium-rank">#${i + 1}</span>
              ${renderPlayerPortrait(r.player_id, r.player_name, r.team, { variant: "bench" })}
              <div class="rc-podium-info">
                <div class="rc-podium-name">${escapeHtml(r.player_name)}</div>
                <div class="rc-podium-score">${r.locked_delta_vs_avg != null ? `${Number(r.locked_delta_vs_avg) >= 0 ? "+" : ""}${Number(r.locked_delta_vs_avg).toFixed(1)}` : Number(r.locked_fpts || 0).toFixed(1)}</div>
                <div class="rc-podium-meta">${Number(r.locked_fpts || 0).toFixed(1)} locked vs ${r.season_avg != null ? `${Number(r.season_avg).toFixed(1)} avg` : "—"}</div>
                <div class="rc-podium-meta muted">${escapeHtml(r.owner || "")} · ${r.bust_type === "MISSED_SPIKE" ? `Left ${Number(r.pts_left || 0).toFixed(1)}` : "Cold week"}</div>
              </div>
            </div>`).join("");
          columns = [
            { key: "rank", label: "#", type: "rank" },
            { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true },
            { key: "owner", label: "Manager", type: "text" },
            { key: "bust_label", label: "Type", type: "badge" },
            { key: "locked_fpts", label: "Locked", type: "num", decimals: 1, grad: "seq" },
            { key: "season_avg", label: "Prior Avg", type: "num", decimals: 1 },
            { key: "locked_delta_vs_avg", label: "vs Avg", type: "num", decimals: 1, signed: true, grad: "div" },
            { key: "peak_fpts", label: "Peak", type: "num", decimals: 1 },
            { key: "pts_left", label: "Left", type: "num", decimals: 1, grad: "rev" },
          ];
        } else {
          rows = Array.isArray(sb.bench_and_fa) ? sb.bench_and_fa : [];
          podiumHtml = rows.slice(0, 3).map((r, i) => `
            <div class="rc-podium-card rank-${i + 1}">
              <span class="rc-podium-rank">#${i + 1}</span>
              ${renderPlayerPortrait(r.player_id, r.player_name, r.team, { variant: "bench" })}
              <div class="rc-podium-info">
                <div class="rc-podium-name">${escapeHtml(r.player_name)}</div>
                <div class="rc-podium-score">${Number(r.peak_fpts || 0).toFixed(1)}</div>
                <div class="rc-podium-meta">${escapeHtml(r.roster_status === "BENCH" ? `Bench · ${r.owner}` : "Free Agent")}</div>
                <div class="rc-podium-meta muted">${escapeHtml(r.peak_line || r.peak_opp || "")}</div>
              </div>
            </div>`).join("");
          columns = [
            { key: "rank", label: "#", type: "rank" },
            { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true },
            { key: "roster_status", label: "Status", type: "badge" },
            { key: "owner", label: "Owner", type: "text" },
            { key: "peak_fpts", label: "Peak FPTS", type: "num", decimals: 1, grad: "seq" },
            { key: "season_avg", label: "Prior Avg", type: "num", decimals: 1 },
            { key: "delta_vs_avg", label: "±Avg", type: "num", decimals: 1, signed: true, grad: "div" },
            { key: "peak_line", label: "Stat Line", type: "code" },
          ];
        }
      } else {
        if (activeBoard === "season_games") {
          rows = Array.isArray(sh.top_games) ? sh.top_games : [];
          podiumHtml = rows.slice(0, 3).map((r, i) => `
            <div class="rc-podium-card rank-${i + 1}">
              <span class="rc-podium-rank">#${i + 1}</span>
              ${renderPlayerPortrait(r.player_id, r.player_name, r.team, { variant: "bench" })}
              <div class="rc-podium-info">
                <div class="rc-podium-name">${escapeHtml(r.player_name)}</div>
                <div class="rc-podium-score">${Number(r.fpts || 0).toFixed(1)}</div>
                <div class="rc-podium-meta">Wk ${r.week} · ${escapeHtml(r.opp || "")} · ${escapeHtml(r.date || "")}</div>
                <div class="rc-podium-meta muted">${escapeHtml(r.line || "")}</div>
              </div>
            </div>`).join("");
          columns = [
            { key: "rank", label: "#", type: "rank" },
            { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true },
            { key: "week", label: "Wk", type: "rank" },
            { key: "fpts", label: "Game FPTS", type: "num", decimals: 1, grad: "seq" },
            { key: "line", label: "Stat Line", type: "code" },
            { key: "opp", label: "Opp", type: "text" },
            { key: "date", label: "Date", type: "code" },
            { key: "owner", label: "Cur Owner", type: "text" },
          ];
        } else if (activeBoard === "season_locked") {
          rows = Array.isArray(sh.top_locked) ? sh.top_locked : [];
          podiumHtml = rows.slice(0, 3).map((r, i) => `
            <div class="rc-podium-card rank-${i + 1}">
              <span class="rc-podium-rank">#${i + 1}</span>
              ${renderPlayerPortrait(r.player_id, r.player_name, r.team, { variant: "bench" })}
              <div class="rc-podium-info">
                <div class="rc-podium-name">${escapeHtml(r.player_name)}</div>
                <div class="rc-podium-score">${Number(r.locked_fpts || 0).toFixed(1)}</div>
                <div class="rc-podium-meta">Wk ${r.week} · ${escapeHtml(r.owner || "")} · ${escapeHtml(r.slot || "")}</div>
                <div class="rc-podium-meta muted">${r.is_final ? "Final Lock" : "Live"}</div>
              </div>
            </div>`).join("");
          columns = [
            { key: "rank", label: "#", type: "rank" },
            { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true },
            { key: "week", label: "Wk", type: "rank" },
            { key: "owner", label: "Manager", type: "text" },
            { key: "slot", label: "Slot", type: "badge" },
            { key: "locked_fpts", label: "Locked FPTS", type: "num", decimals: 1, grad: "seq" },
          ];
        } else {
          rows = Array.isArray(sh.top_teams) ? sh.top_teams : [];
          podiumHtml = rows.slice(0, 3).map((r, i) => `
            <div class="rc-podium-card rank-${i + 1}">
              <span class="rc-podium-rank">#${i + 1}</span>
              <div class="rc-podium-info">
                <div class="rc-podium-name">${escapeHtml(r.manager || "")}</div>
                <div class="rc-podium-score">${Number(r.points || 0).toFixed(1)}</div>
                <div class="rc-podium-meta">Week ${r.week} · ${escapeHtml(r.result || "")}${r.opp_points != null ? ` (vs ${Number(r.opp_points).toFixed(1)})` : ""}</div>
              </div>
            </div>`).join("");
          columns = [
            { key: "rank", label: "#", type: "rank" },
            { key: "manager", label: "Manager", type: "text", pinned: true },
            { key: "week", label: "Wk", type: "rank" },
            { key: "points", label: "Team FPTS", type: "num", decimals: 1, grad: "seq" },
            { key: "opp_points", label: "Opp FPTS", type: "num", decimals: 1 },
            { key: "result", label: "Result", type: "badge" },
          ];
        }
      }

      const podEl = document.getElementById("rc-podium");
      if (podEl) podEl.innerHTML = podiumHtml;

      renderTable({
        container: "#rc-player-table",
        rows,
        searchable: true,
        defaultSort,
        columns,
        emptyText: "No qualifying players yet for this filter.",
      });
    }

    function renderTeamGrades() {
      renderTable({
        container: "#rc-team-table",
        rows: teamRecap,
        searchable: false,
        defaultSort: { key: "rank", asc: true },
        columns: [
          { key: "rank", label: "#", type: "rank" },
          { key: "grade", label: "Grade", type: "badge" },
          { key: "manager", label: "Manager", type: "player", pinned: true },
          { key: "result", label: "Res", type: "badge" },
          { key: "points", label: "FPTS", type: "num", decimals: 1, grad: "seq" },
          { key: "vs_league_avg", label: "±Avg", type: "num", decimals: 1, signed: true, grad: "div" },
          { key: "delta_vs_prev_week", label: "Δ Prev", type: "num", decimals: 1, signed: true, grad: "div" },
          { key: "allplay_pct", label: "All-Play%", type: "pct", decimals: 0, grad: "seq" },
          { key: "starter_oracle", label: "Max Peak", type: "num", decimals: 1 },
          { key: "pts_left", label: "Pts Left", type: "num", decimals: 1, grad: "rev" },
          { key: "capture_pct", label: "Cap%", type: "pct", decimals: 1, grad: "seq" },
          { key: "top_player_name", label: "Top Starter", type: "text" },
        ],
        legend: [
          ["Max Peak vs Pts Left", "Starter-only Lock-In Oracle (best NBA game per started player). Pts Left measures pure Lock-In timing error."],
        ],
      });
      const teamTbl = document.getElementById("rc-team-table");
      if (teamTbl) {
        teamTbl.querySelectorAll("tbody tr").forEach((tr) => {
          const nameCell = tr.querySelector("td.player-cell");
          if (nameCell) {
            nameCell.style.cursor = "pointer";
            nameCell.addEventListener("click", () => {
              const nm = nameCell.textContent.trim();
              if (nm) _openManagerDossierSheet(nm);
            });
          }
        });
      }
    }

    // Wire subtabs
    wireSubDeck(view, "data-rc-sub", "rc-panel-", "recapSubTab", (sub) => {
      if (sub === "players") renderPlayerBoard();
      else if (sub === "teams") renderTeamGrades();
    });
    if (rSub === "players") renderPlayerBoard();
    else if (rSub === "teams") renderTeamGrades();

    // Wire scope & owner filters
    view.querySelectorAll("[data-rc-scope]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.recapPlayerScope = btn.dataset.rcScope;
        view.querySelectorAll("[data-rc-scope]").forEach((b) => b.classList.toggle("active", b === btn));
        renderPlayerBoard();
      });
    });
    view.querySelectorAll("[data-rc-own]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.recapOwnerFilter = btn.dataset.rcOwn;
        view.querySelectorAll("[data-rc-own]").forEach((b) => b.classList.toggle("active", b === btn));
        renderPlayerBoard();
      });
    });

    // Wire week selectors
    const goWeek = (targetW) => {
      state.recapWeek = Number(targetW);
      loadRecap(false);
    };
    const wSel = document.getElementById("rc-week-select");
    if (wSel) wSel.addEventListener("change", () => goWeek(wSel.value));
    const jLive = document.getElementById("rc-jump-live");
    if (jLive) jLive.addEventListener("click", () => goWeek(liveWk));
    const jPrev = document.getElementById("rc-jump-prev");
    if (jPrev) jPrev.addEventListener("click", () => goWeek(lastFinalWk));

    // Wire Copy Recap button
    const copyBtn = document.getElementById("rc-copy-btn");
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        const txt = String(data.share_text || "");
        try {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            await navigator.clipboard.writeText(txt);
          } else {
            const ta = document.createElement("textarea");
            ta.value = txt;
            document.body.appendChild(ta);
            ta.select();
            document.execCommand("copy");
            ta.remove();
          }
          showToast(`Copied Week ${wk} recap to clipboard!`);
        } catch (_) {
          showToast("Could not copy automatically — select text to copy.", true);
        }
      });
    }

    // Wire manager clicks on award & matchup cards
    view.querySelectorAll("[data-rc-mgr]").forEach((el) => {
      el.addEventListener("click", () => {
        const mgr = el.dataset.rcMgr;
        if (mgr) _openManagerDossierSheet(mgr);
      });
    });
  }

  // ------------------------------------------------------------------ TAB 2: WEEKLY GUIDE & SLATE
  async function loadGuide(force = false, opts = {}) {
    const key = `guide:${state.leagueId}:${state.week}:${state.user}`;
    if (!force && state.cache[key]) {
      renderGuide(state.cache[key]);
      return;
    }
    setSkeleton("guide");
    const data = await apiPost("/api/guide", {
      league_id: state.leagueId,
      week: state.week || null,
      user: state.user,
      slot_sims: state.simWorlds,
    }, opts);
    state.cache[key] = data;
    renderGuide(data);
  }

  function renderGuide(guide) {
    const view = document.getElementById("view-guide");
    if (!view) return;
    const tp = guide.team_profile;
    const pos = guide.posture;
    const toneCls = pos.tone === "favorable" ? "lock" : (pos.tone === "underdog" ? "pass" : "stream");
    const pillCls = pos.tone === "favorable" ? "badge-emerald" : (pos.tone === "underdog" ? "badge-amber" : "badge-cyan");
    const slate = guide.daily_slate || [];
    if (state.guideDayIdx >= slate.length) state.guideDayIdx = 0;

    const gSub = ["overview", "slate", "deep"].includes(state.guideSubTab) ? state.guideSubTab : "overview";

    view.innerHTML = `
      <div class="call-card ${toneCls}" style="margin-bottom:10px;">
        <div class="call-head">
          <div>
            <span class="call-player">Weekly Posture: ${escapeHtml(pos.label)}</span>
          </div>
          <div style="display:flex;gap:8px;align-items:center;">
            <span class="badge ${pillCls}">Week ${guide.week} Gameplan</span>
            <button type="button" class="btn btn-xs btn-primary" id="dl-guide-md">⬇️ Export .md</button>
          </div>
        </div>
        <div class="call-why">${escapeHtml(pos.advice)}</div>
      </div>

      <div class="gd-subdeck">
        <div class="subdeck-tabs-3" role="tablist" aria-label="Weekly Guide sections">
          <button type="button" role="tab" id="guide-tab-overview" class="gd-subtab" data-guide-sub="overview" aria-selected="${gSub === "overview"}" tabindex="${gSub === "overview" ? "0" : "-1"}">Overview</button>
          <button type="button" role="tab" id="guide-tab-slate" class="gd-subtab" data-guide-sub="slate" aria-selected="${gSub === "slate"}" tabindex="${gSub === "slate" ? "0" : "-1"}">Daily Slate</button>
          <button type="button" role="tab" id="guide-tab-deep" class="gd-subtab" data-guide-sub="deep" aria-selected="${gSub === "deep"}" tabindex="${gSub === "deep" ? "0" : "-1"}">Roster Deep Dive</button>
        </div>

        <div role="tabpanel" id="guide-panel-overview" class="subdeck-panel" aria-labelledby="guide-tab-overview"${gSub === "overview" ? "" : " hidden"}>
          <div class="kpi-grid">
            <div class="kpi-card">
              <div class="kpi-lbl">Remaining Open Games</div>
              <div class="kpi-val kpi-cyan">${tp.my_open_games} games</div>
              <div class="kpi-sub">Opponent: ${tp.opp_open_games} games</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-lbl">Power Rank &amp; Playoff Odds</div>
              <div class="kpi-val">#${tp.power_rank || "—"}</div>
              <div class="kpi-sub">PO ${(tp.playoff_pct || 0).toFixed(0)}% • Title ${(tp.champ_pct || 0).toFixed(1)}%</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-lbl">Top-3 Star Share</div>
              <div class="kpi-val">${tp.star_share_pct.toFixed(1)}%</div>
              <div class="kpi-sub">League Avg: ${tp.league_star_share_pct.toFixed(1)}%</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-lbl">Injury Watch</div>
              <div class="kpi-val">${tp.injured_players.length} flagged</div>
              <div class="kpi-sub">${tp.injured_players.length ? escapeHtml(tp.injured_players.slice(0, 2).join(", ")) : "Clean roster"}</div>
            </div>
          </div>

          <div class="two-col-wide">
            <div class="chart-card" style="margin-bottom:0;"><div id="guide-pos-chart" class="chart-box" style="min-height:270px;"></div></div>
            <div class="glass-card">
              <div class="kpi-lbl" style="margin-bottom:8px;">Roster Identity &amp; Matchup Outlook</div>
              <div class="call-why">
                <b>Strengths:</b> ${escapeHtml(tp.strengths.length ? tp.strengths.join(", ") : "Balanced across positions")}<br><br>
                <b>Focus / Upgrade Areas:</b> ${escapeHtml(tp.focus_areas.length ? tp.focus_areas.join(", ") : "No major positional holes")}<br><br>
                <b>Bench Avg EV:</b> <span class="mono">${tp.bench_avg_ev.toFixed(1)}</span> FPTS/wk<br><br>
                <b>Projected Total:</b> <span class="mono">${guide.my_proj.toFixed(1)}</span> (10th–90th: <span class="mono">${escapeHtml(guide.my_range)}</span>)
              </div>
              <div style="margin-top:12px;">
                <button type="button" class="btn btn-sm btn-primary" id="guide-upgrade-waivers-btn">Upgrade Weakest Spot →</button>
              </div>
            </div>
          </div>
        </div>

        <div role="tabpanel" id="guide-panel-slate" class="subdeck-panel" aria-labelledby="guide-tab-slate"${gSub === "slate" ? "" : " hidden"}>
          <div class="section-header" style="margin-bottom:8px;">
            <div>
              <div class="section-title">Day-by-Day Slate &amp; Expectations</div>
              <div class="section-sub">Switch days to inspect exact v6 projections, Vegas totals, DvP boosts &amp; DP cutoffs</div>
            </div>
          </div>
          ${slate.length ? `
            <div class="control-bar">
              <div class="segmented" id="guide-day-pills">
                ${slate.map((d, i) => `<button type="button" class="seg-btn${i === state.guideDayIdx ? " active" : ""}" data-idx="${i}">${escapeHtml(d.day_label)} (${d.my_starter_count}g)</button>`).join("")}
              </div>
              <span class="section-sub" id="guide-day-cap"></span>
            </div>
            <div id="guide-my-day-table"></div>
            <details class="pro-details" id="guide-opp-day-wrap" style="margin-top:8px;">
              <summary id="guide-opp-day-summary">👀 Opponent Starters</summary>
              <div class="pro-details-body" id="guide-opp-day-table"></div>
            </details>
          ` : `<div class="glass-card muted">No remaining games left on this week's slate.</div>`}
        </div>

        <div role="tabpanel" id="guide-panel-deep" class="subdeck-panel" aria-labelledby="guide-tab-deep"${gSub === "deep" ? "" : " hidden"}>
          <div class="section-header" style="margin-bottom:8px;">
            <div>
              <div class="section-title">Player-by-Player Per-Game Deep Dive</div>
              <div class="section-sub">Every starter's upcoming slate, cutoffs &amp; context</div>
            </div>
            <div class="segmented" id="guide-scope-seg">
              <button type="button" class="seg-btn${state.guideScope === "action" ? " active" : ""}" data-scope="action">Action Needed</button>
              <button type="button" class="seg-btn${state.guideScope === "starters" ? " active" : ""}" data-scope="starters">All Starters</button>
              <button type="button" class="seg-btn${state.guideScope === "all" ? " active" : ""}" data-scope="all">Full Roster</button>
            </div>
          </div>
          <div id="guide-deep-table"></div>
          ${(guide.opp_threats || []).length ? `
            <details class="pro-details" style="margin-top:10px;">
              <summary>🚨 Opponent Remaining Ceiling Threats (${guide.opp_threats.length})</summary>
              <div class="pro-details-body" id="guide-threats-table"></div>
            </details>` : ""}
        </div>
      </div>
      ${renderMethodologyHtml("guide")}
    `;

    wireSubDeck(view, "data-guide-sub", "guide-panel-", "guideSubTab", (sub) => {
      if (sub === "overview") {
        Charts.plotPosComparison("guide-pos-chart", guide.my_team, tp.pos_comparison);
      }
    });
    if (gSub === "overview") {
      Charts.plotPosComparison("guide-pos-chart", guide.my_team, tp.pos_comparison);
    }

    document.getElementById("dl-guide-md").addEventListener("click", () => {
      const blob = new Blob([guide.markdown || ""], { type: "text/markdown" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `weekly_guide_wk${guide.week}_${guide.my_team}.md`;
      a.click();
    });

    function paintDay(idx) {
      state.guideDayIdx = idx;
      view.querySelectorAll("#guide-day-pills .seg-btn").forEach((b, i) => b.classList.toggle("active", i === idx));
      const d = slate[idx];
      if (!d) return;
      document.getElementById("guide-day-cap").textContent =
        `Leverage: ${d.leverage} • Your Starters: ${d.my_starter_count} • Opp Starters: ${d.opp_starter_count}`;
      renderTable({
        container: "#guide-my-day-table",
        rows: d.my_games || [],
        searchable: false,
        columns: [
          { key: "slot", label: "Slot", type: "badge", help: "Starter or bench slot" },
          { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true, help: "Player full name & NBA team" },
          { key: "matchup", label: "Matchup", type: "text", help: "Home/away opponent" },
          { key: "pred", label: "Pred", type: "num", decimals: 1, grad: "seq", help: "v6 projected FPTS for today's game" },
          { key: "floor_ceil", label: "16%–84%", type: "text", help: "Conformal 16th% downside to 84th% upside range" },
          { key: "pred_min", label: "Min", type: "num", decimals: 0, grad: "seq", help: "Stage-1 projected minutes" },
          { key: "vegas_total", label: "O/U", type: "num", decimals: 1, grad: "seq", help: "Vegas Over/Under game total" },
          { key: "dvpm", label: "DvP", type: "num", decimals: 2, grad: "seq", help: "Defense-vs-Position multiplier (>1.00 = softer defense)" },
          { key: "cutoff", label: "DP Target", type: "text", help: "Score required tonight to Lock instead of passing" },
          { key: "tags", label: "Context", type: "text", help: "Rest, pace, Vegas & injury context" },
        ],
        legend: [
          ["Pred / 16%–84%", "v6 expected FPTS and conformal downside/upside band"],
          ["Min / O/U / DvP", "Projected minutes, Vegas total & opponent Defense-vs-Position boost"],
          ["DP Target", "Minimum game score needed to justify locking tonight"],
        ],
        colorKey: "Blue → Emerald highlights higher Pred, Min, Vegas O/U & DvP matchup spots.",
      });
      const oppWrap = document.getElementById("guide-opp-day-wrap");
      if ((d.opp_games || []).length) {
        oppWrap.classList.remove("hidden");
        document.getElementById("guide-opp-day-summary").textContent = `👀 Opponent Starters on ${d.day_label} (${d.opp_games.length})`;
        renderTable({
          container: "#guide-opp-day-table",
          rows: d.opp_games,
          searchable: false,
          columns: [
            { key: "slot", label: "Slot", type: "badge", help: "Opponent slot" },
            { key: "player_name", label: "Opponent", type: "player", teamKey: "team", pinned: true, help: "Opponent player" },
            { key: "matchup", label: "Matchup", type: "text", help: "Opponent game matchup" },
            { key: "current_score", label: "Cur", type: "num", decimals: 1, grad: "seq", help: "Opponent current open or logged score" },
            { key: "pred", label: "Pred", type: "num", decimals: 1, grad: "seq", help: "v6 projected FPTS" },
            { key: "floor_ceil", label: "16%–84%", type: "text", help: "16th–84th percentile range" },
          ],
        });
      } else {
        oppWrap.classList.add("hidden");
      }
    }

    if (slate.length) {
      view.querySelectorAll("#guide-day-pills .seg-btn").forEach((b) => {
        b.addEventListener("click", () => paintDay(Number(b.dataset.idx)));
      });
      paintDay(state.guideDayIdx);
    }

    function paintDeepDive() {
      let cards = guide.player_cards || [];
      if (state.guideScope === "action") {
        cards = cards.filter((c) => c.is_starter && (c.status === "PLAYED_OPEN" || c.status === "UPCOMING"));
      } else if (state.guideScope === "starters") {
        cards = cards.filter((c) => c.is_starter);
      }
      const flatRows = [];
      cards.forEach((c) => {
        if (!c.games || !c.games.length) {
          flatRows.push({
            player_id: c.player_id,
            slot: c.slot,
            player_name: c.player_name,
            team: c.team,
            recommendation: c.recommendation,
            ev_total: c.ev_total,
            game_label: "No games remaining",
            pred: null,
            q16: null,
            q84: null,
            pred_min: null,
            vegas_total: null,
            dvpm: null,
            cutoff: "—",
            tags: c.gameplan,
          });
        } else {
          c.games.forEach((g) => {
            const isFinalGame = String(g.cutoff || "").toLowerCase().includes("final") || g.cutoff_num == null;
            const gameCall = isFinalGame ? "AUTO-LOCK (FINAL)" : `LOCK ≥ ${Number(g.cutoff_num).toFixed(1)}`;
            flatRows.push({
              player_id: c.player_id,
              slot: c.slot,
              player_name: c.player_name,
              team: c.team,
              recommendation: gameCall,
              ev_total: c.ev_total,
              game_label: g.label,
              pred: g.pred,
              q16: g.q16,
              q84: g.q84,
              pred_min: g.pred_min,
              vegas_total: g.vegas_total,
              dvpm: g.dvpm,
              cutoff: g.cutoff,
              tags: g.tags,
            });
          });
        }
      });

      renderTable({
        container: "#guide-deep-table",
        rows: flatRows,
        searchPlaceholder: "Search player or game...",
        columns: [
          { key: "slot", label: "Slot", type: "badge", help: "Lineup slot" },
          { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true, help: "Player full name" },
          { key: "recommendation", label: "Call", type: "badge", help: "Game-level Lock-In action or cutoff threshold" },
          { key: "game_label", label: "Game", type: "text", help: "Scheduled game date & matchup" },
          { key: "pred", label: "Pred", type: "num", decimals: 1, grad: "seq", help: "v6 projected FPTS" },
          { key: "q16", label: "Floor", type: "num", decimals: 1, help: "16th percentile downside" },
          { key: "q84", label: "Ceil", type: "num", decimals: 1, grad: "seq", help: "84th percentile ceiling" },
          { key: "pred_min", label: "Min", type: "num", decimals: 0, grad: "seq", help: "Projected minutes" },
          { key: "vegas_total", label: "O/U", type: "num", decimals: 1, grad: "seq", help: "Vegas game Over/Under" },
          { key: "dvpm", label: "DvP", type: "num", decimals: 2, grad: "seq", help: "Defense-vs-Position multiplier" },
          { key: "cutoff", label: "DP Cut", type: "text", help: "Lock-In threshold for this game" },
          { key: "ev_total", label: "Slot EV", type: "num", decimals: 1, optional: true, grad: "seq", help: "Weekly expected value of slot" },
          { key: "tags", label: "Context", type: "text", help: "Matchup drivers" },
        ],
        legend: [
          ["Floor / Ceil", "16th-percentile floor & 84th-percentile ceiling via conformal split intervals"],
          ["DP Cut", "Score needed to Lock after this game rather than wait for remaining games"],
        ],
        colorKey: "Blue → Emerald highlights higher Pred, Ceil, Min, Vegas O/U & DvP matchups.",
      });
    }

    view.querySelectorAll("#guide-scope-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.guideScope = b.dataset.scope;
        view.querySelectorAll("#guide-scope-seg .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        paintDeepDive();
      });
    });
    paintDeepDive();

    const upBtn = document.getElementById("guide-upgrade-waivers-btn");
    if (upBtn) {
      upBtn.addEventListener("click", () => switchTab("waivers"));
    }

    if ((guide.opp_threats || []).length) {
      renderTable({
        container: "#guide-threats-table",
        rows: guide.opp_threats,
        searchable: false,
        columns: [
          { key: "slot", label: "Slot", type: "badge", help: "Opponent slot" },
          { key: "player_name", label: "Opponent", type: "player", teamKey: "team", pinned: true, help: "Opponent threat player" },
          { key: "status", label: "Status", type: "badge", help: "Slot state" },
          { key: "current_score", label: "Cur", type: "num", decimals: 1, grad: "seq", help: "Current open or banked score" },
          { key: "next_game", label: "Next Game", type: "text", help: "Next opponent matchup" },
          { key: "next_pred", label: "Next Pred", type: "num", decimals: 1, grad: "seq", help: "Next game v6 projection" },
          { key: "max_ceiling", label: "Max Ceil", type: "num", decimals: 1, grad: "seq", help: "Peak 84th% ceiling remaining this week" },
          { key: "ev_total", label: "Slot EV", type: "num", decimals: 1, grad: "seq", help: "Expected weekly slot output" },
          { key: "rem_games", label: "Rem G", type: "rank", help: "Remaining games this week" },
        ],
      });
      const thrEl = document.getElementById("guide-threats-table");
      if (thrEl && !thrEl.dataset.oppClickWired) {
        thrEl.dataset.oppClickWired = "1";
        thrEl.addEventListener("click", (ev) => {
          const cell = ev.target instanceof Element ? ev.target.closest("td.player-cell, .st-mc-head") : null;
          if (!cell || ev.target.closest("button, a")) return;
          const nmTxt = (cell.querySelector(".st-player-name")?.textContent || cell.textContent || "").trim();
          const gdData = state.lastRenderedGameDayData || state.cache[_savedGameDayKey()];
          if (!gdData) return;
          const oppPool = _getCourtRows(gdData, "opp");
          const match = oppPool.find((r) => String(r.player_name || "").trim() === nmTxt || nmTxt.includes(String(r.player_name || "").trim()));
          if (match) _openPlayerSheet(gdData, match, "opp");
        });
      }
    }
  }

  // ------------------------------------------------------------------ TAB 3: WAIVERS & STREAMING
  async function loadWaivers(force = false, opts = {}) {
    const key = `waivers:${state.leagueId}:${state.week}:${state.user}`;
    if (!force && state.cache[key]) {
      renderWaivers(state.cache[key]);
      return;
    }
    setSkeleton("waivers");
    const q = qs({ league_id: state.leagueId, week: state.week || null, user: state.user, slot_sims: state.simWorlds });
    const data = await apiGet(`/api/waivers?${q}`, opts);
    state.cache[key] = data;
    renderWaivers(data);
  }

  function renderWaivers(data) {
    const view = document.getElementById("view-waivers");
    const allRows = data.rows || [];
    const lens = state.waiverLens || "short";
    const activeShortRows = allRows.filter((r) => !r.is_ir_stash);
    const allZeroShort = lens === "short" && activeShortRows.length > 0 && activeShortRows.every((r) => Number(r.ev_gain || 0) <= 0.05 && Number(r.win_pct_gain_pct || 0) <= 0.01);

    const getTop3 = () => {
      if (lens === "ros") {
        if (Array.isArray(data.top3_ros) && data.top3_ros.length) return data.top3_ros;
        return [...allRows].sort((a, b) => (Number(b.ros_weekly_ev || 0) + 0.08 * Number(b.breakout_score || 50)) - (Number(a.ros_weekly_ev || 0) + 0.08 * Number(a.breakout_score || 50))).slice(0, 3);
      }
      if (lens === "blended") {
        return [...allRows].sort((a, b) => Number(b.blended_score || 0) - Number(a.blended_score || 0)).slice(0, 3);
      }
      if (allZeroShort) {
        return [...activeShortRows].sort((a, b) => (Number(b.next_week_ev || 0) * 0.5 + Number(b.ros_weekly_ev || 0) * 0.5) - (Number(a.next_week_ev || 0) * 0.5 + Number(a.ros_weekly_ev || 0) * 0.5)).slice(0, 3);
      }
      if (Array.isArray(data.top3_short) && data.top3_short.length) return data.top3_short;
      return data.top3 || activeShortRows.slice(0, 3);
    };

    const top3 = getTop3();
    const cardsHtml = top3.map((r, i) => {
      let badge = "";
      let badgeCls = "badge-emerald";
      if (lens === "ros") {
        badge = `${Number(r.ros_weekly_ev || 0).toFixed(1)} ROS/wk`;
        badgeCls = Number(r.ros_ev_gain || 0) >= 0 ? "badge-emerald" : "badge-cyan";
      } else if (lens === "blended") {
        badge = `Score ${Number(r.blended_score || 0).toFixed(1)}`;
        badgeCls = "badge-cyan";
      } else if (allZeroShort) {
        badge = `${Number(r.ros_weekly_ev || 0).toFixed(1)} ROS/wk${r.next_week_games != null ? ` · ${r.next_week_games}G Nxt` : ""}`;
        badgeCls = "badge-cyan";
      } else {
        const gNum = r.win_pct_gain_pct !== null && r.win_pct_gain_pct !== undefined
          ? Number(r.win_pct_gain_pct)
          : Number(r.ev_gain || 0);
        badge = r.win_pct_gain_pct !== null && r.win_pct_gain_pct !== undefined
          ? `${gNum >= 0 ? "+" : ""}${gNum.toFixed(2)}% Win%`
          : `${gNum >= 0 ? "+" : ""}${gNum.toFixed(1)} EV`;
        badgeCls = gNum >= 0 ? "badge-emerald" : "badge-amber";
      }
      const tagBadge = r.role_tag ? `<span class="badge st-badge-xs ${r.role_tag === "Sticky Breakout" ? "badge-emerald" : (r.role_tag === "Youth Upside" || r.role_tag === "Durable Core" ? "badge-cyan" : (r.role_tag === "Fragile / Risk" ? "badge-rose" : "badge-amber"))}">${escapeHtml(r.role_tag)}</span>` : "";
      let dropTarget = lens === "ros" ? (r.ros_replaces || r.replaces || "Weakest") : (r.replaces || "Weakest");
      if (dropTarget === "Bench Stash Only") dropTarget = r.ros_replaces || "Stash / Insurance";
      const statLine = lens === "short"
        ? `<b>${escapeHtml(r.positions)}</b> · Rem <b>${Number(r.rem_week_ev || 0).toFixed(1)}</b> (${r.rem_games}G) · Next <b>${Number(r.next_week_ev || 0).toFixed(1)}</b> · ROS <b>${Number(r.ros_weekly_ev || 0).toFixed(1)}</b>`
        : `<b>${escapeHtml(r.positions)}</b> · ROS <b>${Number(r.ros_weekly_ev || 0).toFixed(1)}</b> · PO <b>${Number(r.playoff_weekly_ev || 0).toFixed(1)}</b> · Hlth <b>${r.ros_health_pct ?? "—"}%</b> · Stick <b>${r.stickiness_pct ?? "—"}%</b>`;
      return `
        <button type="button" class="waiver-podium-card is-clickable" data-waiver-podium-idx="${i}" style="text-align:left;width:100%;">
          <div class="wp-head">
            <div class="wp-player">
              ${renderPlayerAvatar(r.player_id, r.player_name, r.team, { size: 36, showTeamCorner: true })}
              <div class="wp-name-col">
                <div class="wp-name">#${i + 1} ${escapeHtml(r.player_name)}</div>
                <div class="wp-tags">${renderTeamLogoBadge(r.team, "nba-logo-xs")} ${tagBadge}</div>
              </div>
            </div>
            <span class="badge ${badgeCls} mono">${escapeHtml(badge)}</span>
          </div>
          <div class="wp-swap-line">
            <span class="wp-add-lbl">ADD</span> <b>${escapeHtml(shortPlayerSurname(r.player_name))}</b>
            <span class="muted">→</span>
            <span class="wp-drop-lbl">DROP</span> <b>${escapeHtml(dropTarget)}</b>
          </div>
          <div class="wp-stats-line">${statLine}</div>
        </button>`;
    }).join("");

    const posChips = [
      ["All", "All"],
      ["Guard (PG/SG)", "G"],
      ["Forward (SF/PF)", "F"],
      ["Center (C)", "C"],
    ];

    view.innerHTML = `
      <div class="section-header" style="margin-bottom:8px;">
        <div>
          <div class="section-title">Waiver Wire &amp; Streaming</div>
          <div class="section-sub">Bipartite slot-legal ADD → DROP impact across short-term streams and ROS upside</div>
        </div>
      </div>
      <div class="waiver-controls-row">
        <div class="segmented" id="waiver-lens-seg">
          ${[
            ["short", "⚡ Stream Now"],
            ["ros", "📈 ROS Breakouts"],
            ["blended", "🔀 Blended"],
          ].map(([k, lbl]) => `<button type="button" class="seg-btn${lens === k ? " active" : ""}" data-lens="${k}">${lbl}</button>`).join("")}
        </div>
        <div class="waiver-filters-group">
          <div class="segmented" id="waiver-pos-seg">
            ${posChips.map(([val, lbl]) => `<button type="button" class="seg-btn${state.waiverPos === val ? " active" : ""}" data-pos="${val}">${lbl}</button>`).join("")}
          </div>
          <label class="pill-check">
            <input type="checkbox" id="waiver-upgrades-cb"${state.waiverUpgradesOnly ? " checked" : ""} /> Upgrades Only
          </label>
        </div>
      </div>
      ${allZeroShort ? `<div class="waiver-stash-note">Your current starters beat available streams this week — showing top next-week volume &amp; ROS upside stashes.</div>` : ""}
      <div class="waiver-podium">${cardsHtml}</div>
      <div id="waivers-table"></div>
      ${renderMethodologyHtml("waivers")}
    `;

    function paintWaiverTable() {
      let rows = allRows.slice();
      if (lens === "short") rows = rows.filter((r) => !r.is_ir_stash);
      if (state.waiverPos === "Guard (PG/SG)") rows = rows.filter((r) => /PG|SG|G/.test(r.positions || ""));
      else if (state.waiverPos === "Forward (SF/PF)") rows = rows.filter((r) => /SF|PF|F/.test(r.positions || ""));
      else if (state.waiverPos === "Center (C)") rows = rows.filter((r) => /C/.test(r.positions || ""));
      if (state.waiverUpgradesOnly) {
        if (lens === "short") {
          rows = rows.filter((r) => Number(r.ev_gain || 0) > 0 || Number(r.win_pct_gain_pct || 0) > 0);
        } else {
          rows = rows.filter((r) => Number(r.ros_ev_gain || 0) > 0);
        }
      }

      let columns;
      let defaultSort;
      let legend;
      let colorKey;

      if (lens === "ros") {
        defaultSort = { key: "ros_weekly_ev", asc: false };
        columns = [
          { key: "player_name", label: "Player", type: "player", teamKey: "team", injuryKey: "injury_status", pinned: true, help: "Free agent or IR stash name, team & injury badge" },
          { key: "positions", label: "Pos", type: "badge", help: "Sleeper eligible positions" },
          { key: "role_tag", label: "Profile", type: "badge", tooltipKey: "role_reason", help: "Empirical role-stickiness / breakout / health tag. Hover or tap for drivers." },
          { key: "ros_weekly_ev", label: "ROS/wk", type: "bar", decimals: 1, help: "Injury- & role-stickiness-adjusted expected weekly Lock-In EV" },
          { key: "ros_ev_gain", label: "ROS +", type: "num", signed: true, decimals: 1, grad: "div", help: "Estimated ROS weekly EV gain vs your roster's weakest swap/bench" },
          { key: "playoff_weekly_ev", label: "PO/wk", type: "num", decimals: 1, grad: "seq", help: "Projected Playoff weekly Lock-In EV (Wks 22–24)" },
          { key: "ros_health_pct", label: "Hlth%", type: "pct", decimals: 0, grad: "seq", help: "Player-specific v6.2 ROS expected availability %" },
          { key: "avail_rate_pct", label: "Dur%", type: "pct", decimals: 0, grad: "seq", help: "Multi-season Empirical-Bayes durability %" },
          { key: "stickiness_pct", label: "Stick%", type: "pct", decimals: 0, grad: "seq", help: "Estimated probability current minutes hold if injured teammates return" },
          { key: "breakout_score", label: "Upside", type: "num", decimals: 0, grad: "seq", help: "0–100 breakout score (youth runway, minutes surge, FPM, tanking context, handcuff upside)" },
          { key: "player_age", label: "Age", type: "num", decimals: 1, help: "Exact player age" },
          { key: "ros_replaces", label: "Drop", type: "text", help: "Weakest roster slot or IR stash comparison for ROS" },
          { key: "next_week_ev", label: "Next Wk", type: "num", decimals: 1, grad: "seq", help: "Projected Lock-In EV next week (0 for IR stashes)" },
          { key: "rem_week_ev", label: "Rem EV", type: "num", decimals: 1, optional: true, help: "Remaining EV this scoring week" },
          { key: "tags", label: "Context", type: "text", optional: true, help: "Injury, vacuum & Vegas context" },
          { key: "schedule", label: "Schedule", type: "text", optional: true, help: "Remaining weekly schedule" },
        ];
        legend = [
          ["Profile & Stick%", "Role stickiness separates Sticky Breakouts from Short-Term Rentals when stars return"],
          ["ROS/wk & PO/wk", "Decays temporary injury vacuum after 14 days while keeping long-term IR share"],
          ["Upside (0–100)", "Combines youth runway (≤22), L5 surge, efficiency, tanking context & vet handcuffs"],
        ];
        colorKey = "Emerald badge = Sticky Breakout; Cyan = Youth Upside / Durable Core; Amber = Watch Return / Short-Term Rental / IR Stash; Rose = Fragile.";
      } else if (lens === "blended") {
        defaultSort = { key: "blended_score", asc: false };
        columns = [
          { key: "player_name", label: "Player", type: "player", teamKey: "team", injuryKey: "injury_status", pinned: true, help: "Free agent or IR stash" },
          { key: "positions", label: "Pos", type: "badge", help: "Sleeper eligible positions" },
          { key: "role_tag", label: "Profile", type: "badge", tooltipKey: "role_reason", help: "Empirical role-stickiness / breakout / health tag" },
          { key: "blended_score", label: "Score", type: "bar", decimals: 1, help: "Blended score combining Short-Term EV, Next Wk, ROS EV, and Breakout Upside" },
          { key: "rem_week_ev", label: "Rem EV", type: "num", decimals: 1, grad: "seq", help: "Remaining Lock-In EV this week" },
          { key: "next_week_ev", label: "Next Wk", type: "num", decimals: 1, grad: "seq", help: "Projected Lock-In EV next week" },
          { key: "ros_weekly_ev", label: "ROS/wk", type: "num", decimals: 1, grad: "seq", help: "Adjusted ROS weekly Lock-In EV" },
          { key: "playoff_weekly_ev", label: "PO/wk", type: "num", decimals: 1, grad: "seq", help: "Playoff Wks 22–24 weekly EV" },
          { key: "ros_health_pct", label: "Hlth%", type: "pct", decimals: 0, grad: "seq", help: "Player-specific v6.2 ROS health %" },
          { key: "stickiness_pct", label: "Stick%", type: "pct", decimals: 0, grad: "seq", help: "Role stickiness %" },
          { key: "breakout_score", label: "Upside", type: "num", decimals: 0, grad: "seq", help: "0–100 breakout score" },
          { key: "replaces", label: "Drop", type: "text", help: "Short-term replacement slot" },
        ];
        legend = [
          ["Blended Score", "0.40 × max(Rem, Next Wk) + 0.45 × ROS/wk + 0.15 × (Upside/4) + 1.5 × max(0, EV+)"],
        ];
        colorKey = "Higher Score balances immediate streaming points with lasting rest-of-season value & upside.";
      } else {
        defaultSort = { key: "ev_gain", asc: false };
        columns = [
          { key: "player_name", label: "Player", type: "player", teamKey: "team", injuryKey: "injury_status", pinned: true, help: "Active free agent name & NBA team" },
          { key: "positions", label: "Pos", type: "badge", help: "Sleeper eligible positions" },
          { key: "role_tag", label: "Profile", type: "badge", tooltipKey: "role_reason", help: "Empirical role-stickiness / breakout / health tag. Hover or tap for drivers." },
          { key: "rem_games", label: "G", type: "rank", grad: "seq", help: "Remaining NBA games left this scoring week" },
          { key: "rem_week_ev", label: "Rem EV", type: "bar", decimals: 1, help: "Projected Lock-In EV across remaining games this week" },
          { key: "ev_gain", label: "EV +", type: "num", signed: true, decimals: 1, grad: "div", help: "Net weekly EV gain replacing your weakest legal roster spot" },
          { key: "next_week_ev", label: "Next Wk", type: "num", decimals: 1, grad: "seq", help: "Projected Lock-In EV across next week's schedule" },
          { key: "ros_weekly_ev", label: "ROS/wk", type: "num", decimals: 1, grad: "seq", help: "Rest-of-season adjusted weekly Lock-In EV" },
          { key: "win_pct_gain_pct", label: "Win% +", type: "pct", signed: true, decimals: 2, grad: "div", help: "H2H matchup Win% improvement from adding right now" },
          { key: "replaces", label: "Drop", type: "text", help: "Weakest legal swap candidate on your roster" },
          { key: "tags", label: "Context", type: "text", help: "Schedule density, DvP & Vegas drivers" },
          { key: "playoff_weekly_ev", label: "PO/wk", type: "num", decimals: 1, optional: true, help: "Playoff Wks 22–24 weekly EV" },
          { key: "ros_health_pct", label: "Hlth%", type: "pct", decimals: 0, optional: true, help: "v6.2 ROS health %" },
          { key: "avail_rate_pct", label: "Dur%", type: "pct", decimals: 0, optional: true, help: "Multi-season durability %" },
          { key: "stickiness_pct", label: "Stick%", type: "pct", decimals: 0, optional: true, help: "Role stickiness %" },
          { key: "breakout_score", label: "Upside", type: "num", decimals: 0, optional: true, help: "0–100 breakout score" },
          { key: "player_age", label: "Age", type: "num", decimals: 1, optional: true, help: "Exact player age" },
          { key: "schedule", label: "Schedule", type: "text", optional: true, help: "Full remaining weekly schedule" },
        ];
        legend = [
          ["EV + / Win% +", "Net gain over the weakest legal positional replacement on your roster"],
          ["Rem EV / Next Wk / ROS", "Compare this week's stream against next week & rest-of-season hold value"],
        ];
        colorKey = "Emerald/Rose = positive vs negative EV + and Win% +; Blue → Emerald = higher Next Wk, ROS/wk & G.";
      }

      renderTable({
        container: "#waivers-table",
        rows,
        defaultSort,
        pageSize: 15,
        searchPlaceholder: "Filter free agent, team, profile, drop...",
        columns,
        legend,
        colorKey,
      });
    }

    view.querySelectorAll("#waiver-lens-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.waiverLens = b.dataset.lens;
        renderWaivers(data);
      });
    });
    view.querySelectorAll("#waiver-pos-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.waiverPos = b.dataset.pos;
        view.querySelectorAll("#waiver-pos-seg .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        paintWaiverTable();
      });
    });
    const upCb = document.getElementById("waiver-upgrades-cb");
    if (upCb) {
      upCb.addEventListener("change", () => {
        state.waiverUpgradesOnly = upCb.checked;
        paintWaiverTable();
      });
    }
    view.querySelectorAll("[data-waiver-podium-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const r = top3[Number(btn.dataset.waiverPodiumIdx)];
        if (r) _openWaiverSheet(r, data);
      });
    });
    const wTbl = document.getElementById("waivers-table");
    if (wTbl && !wTbl.dataset.waiverClickWired) {
      wTbl.dataset.waiverClickWired = "1";
      wTbl.addEventListener("click", (ev) => {
        const cell = ev.target instanceof Element ? ev.target.closest("td.player-cell, .st-mc-head") : null;
        if (!cell || ev.target.closest("button, a")) return;
        const nmTxt = (cell.querySelector(".st-player-name")?.textContent || cell.textContent || "").trim();
        const match = allRows.find((r) => String(r.player_name || "").trim() === nmTxt || nmTxt.includes(String(r.player_name || "").trim()));
        if (match) _openWaiverSheet(match, data);
      });
    }
    paintWaiverTable();
  }

  // ------------------------------------------------------------------ TAB 4: TRADE MACHINE & ROS
  async function loadTradeRos(force = false, opts = {}) {
    const key = `ros:${state.leagueId}:${state.week}:${state.user}`;
    if (!force && state.cache[key]) {
      renderTradeRos(state.cache[key]);
      return;
    }
    setSkeleton("trade");
    const q = qs({ league_id: state.leagueId, week: state.week || null, user: state.user });
    const data = await apiGet(`/api/ros?${q}`, opts);
    state.cache[key] = data;
    renderTradeRos(data);
  }

  function renderTradeRos(data) {
    const view = document.getElementById("view-trade");
    const teams = Object.keys(data.team_rosters || {}).filter((n) => n !== state.user).sort();
    if (!state.tradePartner || !teams.includes(state.tradePartner)) {
      state.tradePartner = teams[0] || "";
    }
    const playerOwnerMap = new Map();
    const playerNameMap = new Map();
    Object.entries(data.team_rosters || {}).forEach(([ownerName, plist]) => {
      (plist || []).forEach((p) => {
        playerOwnerMap.set(String(p.player_id), ownerName);
        playerNameMap.set(String(p.player_id), p.full_name || String(p.player_id));
      });
    });

    const tSub = state.tradeSubTab === "board" ? "board" : "builder";
    const mSide = state.tradeMobileSide === "partner" ? "partner" : "my";
    const rosTotal = (data.rows || []).length;
    let _tradeEvalSeq = 0;
    let _tradeEvalTimer = null;
    let _lastEvalRes = null;

    view.innerHTML = `
      <div class="section-header" style="margin-bottom:8px;">
        <div>
          <div class="section-title">Trade Machine &amp; ROS Board</div>
          <div class="section-sub">Compare packages instantly or jump straight from the ROS board into a trade offer</div>
        </div>
        <div class="segmented" id="trade-lens-seg">
          <button type="button" class="seg-btn${!state.tradeLensHealthy ? " active" : ""}" data-hlth="0">Injury-Adjusted ROS</button>
          <button type="button" class="seg-btn${state.tradeLensHealthy ? " active" : ""}" data-hlth="1">Healthy Only</button>
        </div>
      </div>

      <div class="gd-subdeck">
        <div class="trade-subdeck-tabs" role="tablist" aria-label="Trade Machine views">
          <button type="button" role="tab" id="trade-tab-builder" class="gd-subtab" data-trade-sub="builder" aria-selected="${tSub === "builder"}" tabindex="${tSub === "builder" ? "0" : "-1"}">Trade Builder</button>
          <button type="button" role="tab" id="trade-tab-board" class="gd-subtab" data-trade-sub="board" aria-selected="${tSub === "board"}" tabindex="${tSub === "board" ? "0" : "-1"}">ROS Board <span class="gd-tab-cnt muted">${rosTotal}</span></button>
        </div>

        <div role="tabpanel" id="trade-panel-builder" class="subdeck-panel-pad" aria-labelledby="trade-tab-builder"${tSub === "builder" ? "" : " hidden"}>
          <div id="trade-quick-bar" class="trade-quick-bar">
            <div class="trade-qb-info">
              <span id="trade-qb-summary" class="trade-qb-summary">Select players from both rosters to compare EV impact</span>
              <span id="trade-qb-delta" class="badge badge-slate hidden"></span>
            </div>
            <div class="trade-qb-actions">
              <button type="button" id="trade-copy-btn" class="btn btn-xs btn-ghost" disabled>Copy Offer</button>
              <button type="button" id="trade-clear-btn" class="btn btn-xs btn-ghost" disabled>Clear</button>
            </div>
          </div>

          <div id="trade-verdict-box" style="margin-bottom:10px;"></div>
          <div id="trade-inj-box" class="glass-card hidden" style="margin-bottom:12px;"></div>

          <div class="trade-mobile-partner-bar">
            <label class="muted" for="trade-partner-sel-mobile">Partner:</label>
            <select id="trade-partner-sel-mobile" class="st-preset-select" aria-label="Select trade partner">
              ${teams.map((t) => `<option value="${escapeHtml(t)}"${t === state.tradePartner ? " selected" : ""}>${escapeHtml(t)}</option>`).join("")}
            </select>
          </div>
          <div class="trade-side-switch" role="tablist" aria-label="Select roster side">
            <button type="button" role="tab" class="gd-rswitch-btn" data-trade-side="my" aria-selected="${mSide === "my"}">My Roster (${state.tradeGiveA.size})</button>
            <button type="button" role="tab" class="gd-rswitch-btn" data-trade-side="partner" aria-selected="${mSide === "partner"}">${escapeHtml(state.tradePartner || "Partner")} (${state.tradeGiveB.size})</button>
          </div>

          <div class="two-col trade-builder-cols">
            <div class="roster-panel${mSide === "my" ? "" : " mobile-hidden"}" id="trade-panel-a">
              <div class="call-head">
                <span class="call-player">${escapeHtml(state.user)} Sends</span>
                <span class="badge badge-cyan" id="give-a-count">${state.tradeGiveA.size} selected</span>
              </div>
              <div class="roster-chip-list" id="roster-chips-a"></div>
            </div>
            <div class="roster-panel${mSide === "partner" ? "" : " mobile-hidden"}" id="trade-panel-b">
              <div class="call-head">
                <div style="display:flex;align-items:center;gap:8px;min-width:0;">
                  <span class="call-player">Partner:</span>
                  <select id="trade-partner-sel" class="st-preset-select" style="max-width:170px;">
                    ${teams.map((t) => `<option value="${escapeHtml(t)}"${t === state.tradePartner ? " selected" : ""}>${escapeHtml(t)}</option>`).join("")}
                  </select>
                </div>
                <span class="badge badge-cyan" id="give-b-count">${state.tradeGiveB.size} selected</span>
              </div>
              <div class="roster-chip-list" id="roster-chips-b"></div>
            </div>
          </div>
        </div>

        <div role="tabpanel" id="trade-panel-board" class="subdeck-panel-pad" aria-labelledby="trade-tab-board"${tSub === "board" ? "" : " hidden"}>
          <div id="ros-board-table"></div>
        </div>
      </div>
      ${renderMethodologyHtml("trade")}
    `;

    const subBtns = [...view.querySelectorAll("[data-trade-sub]")];
    const activateTradeSub = (targetSub, focusTab = false) => {
      state.tradeSubTab = targetSub;
      state.movesSub = targetSub === "board" ? "ros" : "trade";
      if (typeof _syncHubSubbarUI === "function") {
        _syncHubSubbarUI("moves", state.movesSub);
      }
      subBtns.forEach((b) => {
        const on = b.dataset.tradeSub === targetSub;
        b.setAttribute("aria-selected", on ? "true" : "false");
        b.tabIndex = on ? 0 : -1;
        if (on && focusTab) b.focus();
      });
      const pBuild = document.getElementById("trade-panel-builder");
      const pBoard = document.getElementById("trade-panel-board");
      if (pBuild) pBuild.hidden = targetSub !== "builder";
      if (pBoard) pBoard.hidden = targetSub !== "board";
      if (targetSub === "board") {
        window.dispatchEvent(new Event("resize"));
      }
    };
    subBtns.forEach((btn, idx) => {
      btn.addEventListener("click", () => activateTradeSub(btn.dataset.tradeSub));
      btn.addEventListener("keydown", (e) => {
        let next = -1;
        if (e.key === "ArrowRight") next = (idx + 1) % subBtns.length;
        else if (e.key === "ArrowLeft") next = (idx - 1 + subBtns.length) % subBtns.length;
        if (next >= 0) {
          e.preventDefault();
          activateTradeSub(subBtns[next].dataset.tradeSub, true);
        }
      });
    });

    const sideBtns = [...view.querySelectorAll("[data-trade-side]")];
    const syncSideSwitchUI = () => {
      sideBtns.forEach((b) => {
        const isMy = b.dataset.tradeSide === "my";
        b.setAttribute("aria-selected", (isMy ? state.tradeMobileSide !== "partner" : state.tradeMobileSide === "partner") ? "true" : "false");
        b.textContent = isMy
          ? `My Roster (${state.tradeGiveA.size})`
          : `${state.tradePartner || "Partner"} (${state.tradeGiveB.size})`;
      });
      const pA = document.getElementById("trade-panel-a");
      const pB = document.getElementById("trade-panel-b");
      if (pA) pA.classList.toggle("mobile-hidden", state.tradeMobileSide === "partner");
      if (pB) pB.classList.toggle("mobile-hidden", state.tradeMobileSide !== "partner");
    };
    sideBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.tradeMobileSide = btn.dataset.tradeSide;
        syncSideSwitchUI();
      });
    });

    function syncTradeQuickBar(evalRes = null) {
      const aN = state.tradeGiveA.size;
      const bN = state.tradeGiveB.size;
      const sumEl = document.getElementById("trade-qb-summary");
      const dEl = document.getElementById("trade-qb-delta");
      const clrBtn = document.getElementById("trade-clear-btn");
      const copyBtn = document.getElementById("trade-copy-btn");
      if (clrBtn) clrBtn.disabled = (aN === 0 && bN === 0);
      if (copyBtn) copyBtn.disabled = (aN === 0 && bN === 0);
      if (sumEl) {
        sumEl.textContent = (aN === 0 && bN === 0)
          ? "Select players from both rosters to compare EV impact"
          : `You send ${aN} ↔ ${state.tradePartner} sends ${bN}`;
      }
      if (dEl) {
        if (evalRes && (aN > 0 || bN > 0)) {
          const dA = Number(evalRes.a_delta_weekly_ev || 0);
          dEl.textContent = `You ${dA >= 0 ? "+" : ""}${dA.toFixed(2)} EV/wk`;
          dEl.className = `badge ${dA >= 0 ? "badge-emerald" : "badge-rose"} mono`;
          dEl.classList.remove("hidden");
        } else {
          dEl.classList.add("hidden");
        }
      }
      syncSideSwitchUI();
    }

    function renderChips() {
      const listA = (data.team_rosters[state.user] || []);
      const listB = (data.team_rosters[state.tradePartner] || []);
      const mapChips = (list, setObj, targetId) => {
        const el = document.getElementById(targetId);
        if (!el) return;
        el.innerHTML = list.map((p) => {
          const sel = setObj.has(p.player_id);
          const inj = p.injury_status && p.injury_status !== "Healthy" ? `<span class="badge badge-rose">${escapeHtml(p.injury_status)}</span>` : "";
          const av = renderPlayerAvatar(p.player_id, p.full_name, p.team, { size: 22 });
          return `<button type="button" class="roster-chip${sel ? " selected" : ""}" data-pid="${escapeHtml(p.player_id)}" aria-pressed="${sel ? "true" : "false"}">${av}<span class="roster-chip-name">${escapeHtml(p.full_name)}</span>${renderTeamLogoBadge(p.team, "nba-logo-xs")}${inj}</button>`;
        }).join("");
        el.querySelectorAll(".roster-chip").forEach((btn) => {
          btn.addEventListener("click", () => {
            const pid = btn.dataset.pid;
            if (setObj.has(pid)) setObj.delete(pid); else setObj.add(pid);
            renderChips();
            scheduleTradeEval(380);
          });
        });
      };
      mapChips(listA, state.tradeGiveA, "roster-chips-a");
      mapChips(listB, state.tradeGiveB, "roster-chips-b");
      const aCnt = document.getElementById("give-a-count");
      const bCnt = document.getElementById("give-b-count");
      if (aCnt) aCnt.textContent = `${state.tradeGiveA.size} selected`;
      if (bCnt) bCnt.textContent = `${state.tradeGiveB.size} selected`;
      syncTradeQuickBar(null);

      // Check injured players in trade
      const allSel = [...listA, ...listB].filter((p) => (state.tradeGiveA.has(p.player_id) || state.tradeGiveB.has(p.player_id)) && ["Out", "IR", "OFS", "SUS", "DTD", "Doubtful", "Questionable"].includes(p.injury_status));
      const injBox = document.getElementById("trade-inj-box");
      if (injBox) {
        if (allSel.length && !state.tradeLensHealthy) {
          injBox.classList.remove("hidden");
          injBox.innerHTML = `<div class="kpi-lbl" style="margin-bottom:6px;">🩺 Custom ROS Return / Availability % Override</div>` + allSel.map((p) => {
            const val = state.tradeHealthPct[p.player_id] ?? p.default_health_pct;
            state.tradeHealthPct[p.player_id] = val;
            return `<div class="inj-slider-row">
              <span class="inj-slider-name">${escapeHtml(p.full_name)} (${escapeHtml(p.injury_status)})</span>
              <input type="range" min="0" max="96" step="5" value="${val}" class="inj-slider" data-pid="${escapeHtml(p.player_id)}" style="flex:1;min-width:120px;" />
              <span class="mono" style="min-width:40px;text-align:right;">${val}%</span>
            </div>`;
          }).join("");
          injBox.querySelectorAll(".inj-slider").forEach((sl) => {
            sl.addEventListener("input", () => {
              state.tradeHealthPct[sl.dataset.pid] = Number(sl.value);
              sl.nextElementSibling.textContent = `${sl.value}%`;
            });
            sl.addEventListener("change", () => scheduleTradeEval(250));
          });
        } else {
          injBox.classList.add("hidden");
        }
      }
    }

    function renderEmptyTradeVerdict() {
      const box = document.getElementById("trade-verdict-box");
      if (!box) return;
      box.innerHTML = `
        <div class="kpi-grid trade-verdict-placeholder" style="margin-bottom:0;">
          <div class="kpi-card">
            <div class="kpi-lbl">Your Weekly EV Δ</div>
            <div class="kpi-val">—</div>
            <div class="kpi-sub">Pick players below to simulate</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-lbl">${escapeHtml(state.tradePartner || "Partner")} Weekly EV Δ</div>
            <div class="kpi-val">—</div>
            <div class="kpi-sub">Playoff Wks 22–24 Δ: —</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-lbl">Waiver Replacement Baseline</div>
            <div class="kpi-val">—</div>
            <div class="kpi-sub">Uneven deals credit open-slot floor</div>
          </div>
        </div>`;
    }

    function scheduleTradeEval(delayMs = 380) {
      if (_tradeEvalTimer) clearTimeout(_tradeEvalTimer);
      const dEl = document.getElementById("trade-qb-delta");
      if (dEl && (state.tradeGiveA.size > 0 || state.tradeGiveB.size > 0)) {
        dEl.textContent = "Updating…";
        dEl.className = "badge badge-slate mono";
        dEl.classList.remove("hidden");
      }
      _tradeEvalTimer = setTimeout(() => {
        _tradeEvalTimer = null;
        evaluateCurrentTrade();
      }, delayMs);
    }

    async function evaluateCurrentTrade() {
      if (_tradeEvalTimer) { clearTimeout(_tradeEvalTimer); _tradeEvalTimer = null; }
      const mySeq = ++_tradeEvalSeq;
      const box = document.getElementById("trade-verdict-box");
      const aN = state.tradeGiveA.size;
      const bN = state.tradeGiveB.size;
      if (aN === 0 && bN === 0) {
        _lastEvalRes = null;
        renderEmptyTradeVerdict();
        syncTradeQuickBar(null);
        return;
      }
      const dEl = document.getElementById("trade-qb-delta");
      if (dEl) {
        dEl.textContent = "Updating…";
        dEl.className = "badge badge-slate mono";
        dEl.classList.remove("hidden");
      }
      const healthOverrides = {};
      Object.entries(state.tradeHealthPct).forEach(([pid, pct]) => {
        if (state.tradeGiveA.has(pid) || state.tradeGiveB.has(pid)) healthOverrides[pid] = pct / 100;
      });
      try {
        const res = await apiPost("/api/trade/evaluate", {
          league_id: state.leagueId,
          week: state.week || null,
          user: state.user,
          partner: state.tradePartner,
          give_a_ids: [...state.tradeGiveA],
          give_b_ids: [...state.tradeGiveB],
          use_healthy_only: state.tradeLensHealthy,
          health_overrides: state.tradeLensHealthy ? {} : healthOverrides,
        }, { silent: true });
        if (mySeq !== _tradeEvalSeq) return;
        _lastEvalRes = res;
        syncTradeQuickBar(res);
        const aCls = res.a_delta_weekly_ev >= 0 ? "kpi-pos" : "kpi-neg";
        const bCls = res.b_delta_weekly_ev >= 0 ? "kpi-pos" : "kpi-neg";
        const openSlotSub = aN > bN
          ? `Freed spot adds +${res.replacement_weekly_ev.toFixed(1)}/wk stream floor (${aN}-for-${bN} consolidation)`
          : (bN > aN
            ? `Partner frees +${res.replacement_weekly_ev.toFixed(1)}/wk stream spot (${aN}-for-${bN})`
            : `Mode: ${escapeHtml(res.mode)}`);
        if (box) {
          box.innerHTML = `
            <div class="kpi-grid" style="margin-bottom:0;">
              <div class="kpi-card">
                <div class="kpi-lbl">${escapeHtml(res.team_a)} Weekly EV Δ</div>
                <div class="kpi-val ${aCls}">${res.a_delta_weekly_ev >= 0 ? "+" : ""}${res.a_delta_weekly_ev.toFixed(2)}</div>
                <div class="kpi-sub">Playoff Wks 22–24 Δ: ${res.a_delta_playoff_ev >= 0 ? "+" : ""}${res.a_delta_playoff_ev.toFixed(2)}</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-lbl">${escapeHtml(res.team_b)} Weekly EV Δ</div>
                <div class="kpi-val ${bCls}">${res.b_delta_weekly_ev >= 0 ? "+" : ""}${res.b_delta_weekly_ev.toFixed(2)}</div>
                <div class="kpi-sub">Playoff Wks 22–24 Δ: ${res.b_delta_playoff_ev >= 0 ? "+" : ""}${res.b_delta_playoff_ev.toFixed(2)}</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-lbl">Waiver Replacement Baseline</div>
                <div class="kpi-val kpi-cyan">${res.replacement_weekly_ev.toFixed(1)} / wk</div>
                <div class="kpi-sub">${openSlotSub}</div>
              </div>
            </div>`;
        }
      } catch (err) {
        if (mySeq !== _tradeEvalSeq) return;
        showErrorBanner(err.message, evaluateCurrentTrade);
        showToast(err.message, true);
      }
    }

    const tradeCopyBtn = document.getElementById("trade-copy-btn");
    if (tradeCopyBtn) {
      tradeCopyBtn.addEventListener("click", async () => {
        const sendNames = [...state.tradeGiveA].map((id) => playerNameMap.get(String(id)) || id);
        const recvNames = [...state.tradeGiveB].map((id) => playerNameMap.get(String(id)) || id);
        const lines = [
          `Trade Offer (${state.user} ↔ ${state.tradePartner})`,
          `${state.user} sends: ${sendNames.length ? sendNames.join(", ") : "None"}`,
          `${state.tradePartner} sends: ${recvNames.length ? recvNames.join(", ") : "None"}`,
        ];
        if (_lastEvalRes) {
          lines.push(
            `Weekly EV Δ: ${state.user} ${_lastEvalRes.a_delta_weekly_ev >= 0 ? "+" : ""}${_lastEvalRes.a_delta_weekly_ev.toFixed(2)} | ${state.tradePartner} ${_lastEvalRes.b_delta_weekly_ev >= 0 ? "+" : ""}${_lastEvalRes.b_delta_weekly_ev.toFixed(2)}`,
            `Playoff Wks 22–24 Δ: ${state.user} ${_lastEvalRes.a_delta_playoff_ev >= 0 ? "+" : ""}${_lastEvalRes.a_delta_playoff_ev.toFixed(2)} | ${state.tradePartner} ${_lastEvalRes.b_delta_playoff_ev >= 0 ? "+" : ""}${_lastEvalRes.b_delta_playoff_ev.toFixed(2)}`
          );
        }
        try {
          await navigator.clipboard.writeText(lines.join("\n"));
          showToast("Trade offer copied to clipboard.");
        } catch (_) {
          showToast("Could not copy to clipboard.", true);
        }
      });
    }

    const tradeClearBtn = document.getElementById("trade-clear-btn");
    if (tradeClearBtn) {
      tradeClearBtn.addEventListener("click", () => {
        state.tradeGiveA.clear();
        state.tradeGiveB.clear();
        _tradeEvalSeq += 1;
        _lastEvalRes = null;
        renderChips();
        renderEmptyTradeVerdict();
        syncTradeQuickBar(null);
      });
    }

    function paintRosTable() {
      const rows = (data.rows || []).map((r) => ({
        ...r,
        _owner: playerOwnerMap.get(String(r.player_id)) || "Waivers",
        po_ev_disp: state.tradeLensHealthy ? r.playoff_healthy_ev : r.playoff_weekly_ev,
      }));
      renderTable({
        container: "#ros-board-table",
        rows,
        defaultSort: { key: "weekly_lockin_ev", asc: false },
        searchPlaceholder: "Search player, team, owner...",
        columns: [
          { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true, help: "Player full name & NBA team" },
          { key: "_owner", label: "Owner", type: "text", help: "Current Sleeper manager or Waivers" },
          {
            key: "_trade_act",
            label: "Action",
            type: "action",
            sortable: false,
            actionLabel: (r) => (r._owner !== state.user && r._owner !== "Waivers" ? "Trade →" : ""),
            actionClass: "btn-ghost",
            onAction: (r) => {
              const owner = r._owner;
              if (!owner || owner === state.user || owner === "Waivers") return;
              if (state.tradePartner !== owner) {
                state.tradePartner = owner;
                state.tradeGiveB.clear();
                const sel = document.getElementById("trade-partner-sel");
                const selMob = document.getElementById("trade-partner-sel-mobile");
                if (sel) sel.value = owner;
                if (selMob) selMob.value = owner;
              }
              state.tradeGiveB.add(String(r.player_id));
              state.tradeMobileSide = "partner";
              activateTradeSub("builder");
              renderChips();
              evaluateCurrentTrade();
              const viewEl = document.getElementById("view-trade");
              if (viewEl) viewEl.scrollIntoView({ behavior: "smooth", block: "start" });
              showToast(`Added ${r.player_name} (${owner}) to Trade Builder.`);
            },
            help: "Jump straight into Trade Builder targeting this player",
          },
          { key: "injury_status", label: "Status", type: "badge", help: "Current injury designation" },
          { key: "role_tag", label: "Profile", type: "badge", tooltipKey: "role_reason", help: "Empirical role-stickiness / breakout / durability tag. Hover or tap for drivers." },
          { key: "ros_health_pct", label: "Hlth%", type: "pct", decimals: 0, grad: "seq", help: "Expected rest-of-season availability %" },
          { key: "ros_pg_mu", label: "PG", type: "num", decimals: 1, grad: "seq", help: "Projected per-game FPTS when active" },
          { key: "healthy_weekly_ev", label: "Hlth/wk", type: "num", decimals: 1, grad: "seq", help: "Weekly Lock-In EV assuming 100% health" },
          { key: "weekly_lockin_ev", label: "Adj/wk", type: "num", decimals: 1, grad: "seq", help: "Injury- & role-stickiness-adjusted expected weekly Lock-In value" },
          { key: "injury_discount_ev", label: "Drag", type: "num", signed: true, decimals: 1, grad: "div", help: "Weekly Lock-In EV lost to injury risk" },
          { key: "po_ev_disp", label: "PO/wk", type: "num", decimals: 1, grad: "seq", help: "Projected Playoff weekly Lock-In EV (Wks 22–24)" },
          { key: "playoff_games", label: "PO G", type: "rank", grad: "seq", help: "Scheduled NBA games during Sleeper Playoffs" },
          { key: "stickiness_pct", label: "Stick%", type: "pct", decimals: 0, optional: true, help: "Estimated probability current minutes hold if injured teammates return" },
          { key: "breakout_score", label: "Upside", type: "num", decimals: 0, optional: true, help: "0–100 breakout score (youth runway, minutes surge, FPM, tanking context, handcuffs)" },
          { key: "player_age", label: "Age", type: "num", decimals: 1, optional: true, help: "Exact player age" },
          { key: "avail_rate_pct", label: "Dur%", type: "pct", decimals: 0, optional: true, help: "Multi-season Empirical-Bayes durability %" },
        ],
        legend: [
          ["Hlth/wk vs Adj/wk", "Weekly Lock-In value before vs after injury-risk discounting"],
          ["Drag", "Expected weekly Lock-In FPTS lost due to health uncertainty"],
          ["PO/wk & PO G", "Playoff schedule EV & total playoff games (Wks 22–24)"],
        ],
        colorKey: "Blue → Emerald = higher ROS & Playoff value; Rose = heavier injury drag. Tap any player name to inspect.",
      });
      const rosEl = document.getElementById("ros-board-table");
      if (rosEl && !rosEl.dataset.rivalClickWired) {
        rosEl.dataset.rivalClickWired = "1";
        rosEl.addEventListener("click", (ev) => {
          const cell = ev.target instanceof Element ? ev.target.closest("td.player-cell, .st-mc-head") : null;
          if (!cell || ev.target.closest("button, a")) return;
          const nmTxt = (cell.querySelector(".st-player-name")?.textContent || cell.textContent || "").trim();
          const match = rows.find((r) => String(r.player_name || "").trim() === nmTxt || nmTxt.includes(String(r.player_name || "").trim()));
          if (!match) return;
          const owner = match._owner || "Waivers";
          _openRivalSheet(match, owner, (owner && owner !== state.user && owner !== "Waivers") ? () => {
            if (state.tradePartner !== owner) {
              state.tradePartner = owner;
              state.tradeGiveB.clear();
              const sel = document.getElementById("trade-partner-sel");
              const selMob = document.getElementById("trade-partner-sel-mobile");
              if (sel) sel.value = owner;
              if (selMob) selMob.value = owner;
            }
            state.tradeGiveB.add(String(match.player_id));
            state.tradeMobileSide = "partner";
            activateTradeSub("builder");
            renderChips();
            evaluateCurrentTrade();
            showToast(`Added ${match.player_name} (${owner}) to Trade Builder.`);
          } : null);
        });
      }
    }

    const partnerSel = document.getElementById("trade-partner-sel");
    const partnerSelMob = document.getElementById("trade-partner-sel-mobile");
    const onPartnerChange = (val) => {
      state.tradePartner = val;
      if (partnerSel) partnerSel.value = val;
      if (partnerSelMob) partnerSelMob.value = val;
      state.tradeGiveB.clear();
      renderChips();
      evaluateCurrentTrade();
    };
    if (partnerSel) partnerSel.addEventListener("change", (e) => onPartnerChange(e.target.value));
    if (partnerSelMob) partnerSelMob.addEventListener("change", (e) => onPartnerChange(e.target.value));
    view.querySelectorAll("#trade-lens-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.tradeLensHealthy = b.dataset.hlth === "1";
        view.querySelectorAll("#trade-lens-seg .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        renderChips();
        evaluateCurrentTrade();
        paintRosTable();
      });
    });

    renderChips();
    evaluateCurrentTrade();
    paintRosTable();
  }

  // ------------------------------------------------------------------ TAB 5: POWER RANKINGS
  async function loadRankings(force = false, opts = {}) {
    const key = `rankings:${state.leagueId}:${state.week}:${state.rankingsHealthy}`;
    if (!force && state.cache[key]) {
      renderRankings(state.cache[key]);
      return;
    }
    setSkeleton("rankings");
    const q = qs({ league_id: state.leagueId, week: state.week || null, healthy_only: state.rankingsHealthy });
    const data = await apiGet(`/api/rankings?${q}`, opts);
    state.cache[key] = data;
    renderRankings(data);
  }

  function renderRankings(data) {
    const view = document.getElementById("view-rankings");
    const rows = data.rows || [];
    const top3Html = rows.slice(0, 3).map((r) => `
      <button type="button" class="kpi-card is-clickable" data-dossier-manager="${escapeHtml(r.team)}" style="text-align:left;width:100%;">
        <div class="kpi-lbl" style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
          <span>#${r.power_rank} Contender • ${escapeHtml(r.record)}</span>
          <span class="kpi-dossier-cue">Dossier ↗</span>
        </div>
        <div class="kpi-val kpi-cyan" style="font-size:21px;">${escapeHtml(r.team)}</div>
        <div class="kpi-sub">Title: <b>${Number(r.champ_pct).toFixed(1)}%</b> • PO: <b>${Number(r.playoff_pct).toFixed(0)}%</b> • Wk EV: <b>${Number(r.true_weekly_ev).toFixed(1)}</b></div>
      </button>`).join("");

    view.innerHTML = `
      <div class="section-header">
        <div>
          <div class="section-title">League Power Rankings &amp; 10,000-Season Playoff Simulation</div>
          <div class="section-sub">Correlated Lock-In season + 6-team Playoff bracket simulation</div>
        </div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <div class="segmented" id="po-lens-seg">
            <button type="button" class="seg-btn${!state.rankingsHealthy ? " active" : ""}" data-h="0">Injury-Adjusted ROS</button>
            <button type="button" class="seg-btn${state.rankingsHealthy ? " active" : ""}" data-h="1">Healthy Ceiling</button>
          </div>
          <button type="button" class="btn btn-xs btn-ghost" id="rank-copy-top5-btn">Copy Top 5</button>
        </div>
      </div>
      <div class="kpi-grid">${top3Html}</div>
      <div id="rankings-table"></div>
      <div class="chart-card"><div id="rankings-chart" class="chart-box"></div></div>
      ${renderMethodologyHtml("rankings")}
    `;

    view.querySelectorAll("#po-lens-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.rankingsHealthy = b.dataset.h === "1";
        loadRankings(false);
      });
    });
    const copyTop5Btn = document.getElementById("rank-copy-top5-btn");
    if (copyTop5Btn) {
      copyTop5Btn.addEventListener("click", async () => {
        const modeTxt = state.rankingsHealthy ? "Healthy Ceiling" : "Injury-Adjusted ROS";
        const lines = [`Power Rankings (${modeTxt}) — Top 5:`];
        rows.slice(0, 5).forEach((r) => {
          lines.push(`#${r.power_rank} ${r.team} (${r.record}) · Title ${Number(r.champ_pct).toFixed(1)}% · PO ${Number(r.playoff_pct).toFixed(0)}% · Wk EV ${Number(r.true_weekly_ev).toFixed(1)}`);
        });
        try {
          await navigator.clipboard.writeText(lines.join("\n"));
          showToast("Top 5 Power Rankings copied.");
        } catch (_) {
          showToast("Could not copy to clipboard.", true);
        }
      });
    }

    renderTable({
      container: "#rankings-table",
      rows,
      defaultSort: { key: "power_rank", asc: true },
      searchable: false,
      columns: [
        { key: "power_rank", label: "#", type: "rank", grad: "rev", help: "Overall Championship Power Rank" },
        { key: "team", label: "Manager", type: "player", pinned: true, help: "Sleeper manager" },
        { key: "record", label: "Rec", type: "code", sortType: "record", help: "Current H2H record" },
        { key: "true_weekly_ev", label: "Wk EV", type: "num", decimals: 1, grad: "seq", help: "Projected regular-season weekly Lock-In EV" },
        { key: "playoff_weekly_ev", label: "PO EV", type: "num", decimals: 1, grad: "seq", help: "Projected playoff weekly Lock-In EV (Wks 22–24)" },
        { key: "proj_wins", label: "Proj W", type: "num", decimals: 1, grad: "seq", help: "Mean simulated regular-season wins" },
        { key: "playoff_pct", label: "PO %", type: "bar", barMax: 100, suffix: "%", decimals: 1, help: "Probability of qualifying for 6-team playoffs" },
        { key: "bye_pct", label: "Bye %", type: "bar", barMax: 100, suffix: "%", decimals: 1, help: "Probability of Top-2 seed & First-Round Bye" },
        { key: "champ_pct", label: "Title %", type: "bar", barMax: 100, suffix: "%", decimals: 1, help: "Simulated Championship win probability" },
      ],
      legend: [
        ["Wk EV / PO EV", "Expected weekly Lock-In score across remaining regular season vs Playoffs (Wks 22–24)"],
        ["PO % / Bye % / Title %", "Monte Carlo odds across 10,000 simulated seasons"],
      ],
      colorKey: "Blue → Emerald marks top rank (#1), highest EV & Projected Wins; inline bars visualize odds %.",
    });

    Charts.plotPowerOdds("rankings-chart", rows);
  }

  // ------------------------------------------------------------------ TAB 6: MANAGER HISTORY
  async function loadHistory(force = false, opts = {}) {
    const key = `history:${state.leagueId}:${state.histSeason}:${state.histPlayoffs}`;
    if (!force && state.cache[key]) {
      renderHistory(state.cache[key]);
      return;
    }
    setSkeleton("history");
    const q = qs({ league_id: state.leagueId, season: state.histSeason, include_playoffs: state.histPlayoffs });
    const data = await apiGet(`/api/history?${q}`, opts);
    state.cache[key] = data;
    renderHistory(data);
  }

  function renderHistory(data) {
    const view = document.getElementById("view-history");
    const sum = data.summary || [];
    const seasons = data.seasons_available || [];
    const scopeOpts = [
      { key: "current", label: seasons.length ? `Current (${seasons[0]})` : "Current" },
      ...seasons.slice(1).map((s) => ({ key: s, label: `Season ${s}` })),
      { key: "all", label: "All-Time Combined" },
    ];

    const me = sum.find((r) => r.manager === state.user) || sum[0];
    const hasLi = sum.some((r) => r.lockin_skill_pct !== null && r.lockin_skill_pct !== undefined);

    const hSub = ["trends", "optimal", "leaderboard"].includes(state.histSubTab) ? state.histSubTab : "trends";

    view.innerHTML = `
      <div class="section-header" style="margin-bottom:8px;">
        <div>
          <div class="section-title">Historical Manager Rankings &amp; Lock-In Skill</div>
          <div class="section-sub">True schedule-free All-Play performance, Luck, Slot Normalization &amp; Oracle Max Capture</div>
        </div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <div class="segmented" id="hist-season-seg">
            ${scopeOpts.map((s) => `<button type="button" class="seg-btn${state.histSeason === s.key ? " active" : ""}" data-s="${escapeHtml(s.key)}">${escapeHtml(s.label)}</button>`).join("")}
          </div>
          <label class="pill-check">
            <input type="checkbox" id="hist-po-cb"${state.histPlayoffs ? " checked" : ""} /> Playoffs
          </label>
          ${sum.length ? `<button type="button" class="btn btn-xs btn-ghost" id="hist-copy-summary-btn">Copy Summary</button>` : ""}
        </div>
      </div>

      ${me ? `
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-lbl">All-Play Rank &amp; Win%</div>
            <div class="kpi-val kpi-cyan">#${me.allplay_rank} (${Number(me.allplay_win_pct).toFixed(1)}%)</div>
            <div class="kpi-sub">All-Play ${escapeHtml(me.allplay_record)} • H2H ${escapeHtml(me.h2h_record)}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-lbl">Schedule Luck</div>
            <div class="kpi-val ${me.schedule_luck_wins >= 0 ? "kpi-pos" : "kpi-neg"}">${me.schedule_luck_wins >= 0 ? "+" : ""}${Number(me.schedule_luck_wins).toFixed(2)} W</div>
            <div class="kpi-sub">Expected Wins: ${Number(me.expected_h2h_wins).toFixed(1)} W</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-lbl">Avg Score ± Std Dev</div>
            <div class="kpi-val">${Number(me.avg_fpts).toFixed(1)} ± ${Number(me.std_fpts).toFixed(1)}</div>
            <div class="kpi-sub">Norm 9-Slot: ${Number(me.norm_weekly_fpts).toFixed(1)} (${Number(me.fpts_per_slot).toFixed(1)}/slot)</div>
          </div>
          ${me.lockin_skill_pct !== null && me.lockin_skill_pct !== undefined ? `
            <div class="kpi-card">
              <div class="kpi-lbl">Lock-In Skill Grade</div>
              <div class="kpi-val kpi-pos">${escapeHtml(me.lockin_grade)} (${Number(me.lockin_skill_pct).toFixed(1)}%)</div>
              <div class="kpi-sub">${me.skill_vs_passive_wk >= 0 ? "+" : ""}${Number(me.skill_vs_passive_wk).toFixed(1)} pts/wk vs Passive</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-lbl">Oracle Max Capture</div>
              <div class="kpi-val">${Number(me.oracle_capture_pct).toFixed(1)}%</div>
              <div class="kpi-sub">Left ${Number(me.pts_left_per_wk).toFixed(1)}/wk • Perf ${Number(me.perfect_lock_pct).toFixed(0)}%</div>
            </div>` : `
            <div class="kpi-card">
              <div class="kpi-lbl">Lineup Eff %</div>
              <div class="kpi-val">${Number(me.lineup_eff_pct).toFixed(1)}%</div>
              <div class="kpi-sub">Weekly #1 Highs: ${me.weekly_highs}</div>
            </div>`}
        </div>` : `<div class="glass-card muted">No historical weeks found for this selection.</div>`}

      ${sum.length ? `
        <div class="dossier-chip-strip" aria-label="Open manager dossier">${sum.slice(0, 12).map((r) => `<button type="button" class="dossier-mini-chip" data-dossier-manager="${escapeHtml(r.manager)}"><span class="mono">#${r.allplay_rank}</span> ${escapeHtml(r.manager)} <span class="muted">${Number(r.allplay_win_pct || 0).toFixed(0)}%</span></button>`).join("")}</div>
        <div class="gd-subdeck">
          <div class="subdeck-tabs-3" role="tablist" aria-label="Manager History sections">
            <button type="button" role="tab" id="hist-tab-trends" class="gd-subtab" data-hist-sub="trends" aria-selected="${hSub === "trends"}" tabindex="${hSub === "trends" ? "0" : "-1"}">Trends &amp; Charts</button>
            <button type="button" role="tab" id="hist-tab-optimal" class="gd-subtab" data-hist-sub="optimal" aria-selected="${hSub === "optimal"}" tabindex="${hSub === "optimal" ? "0" : "-1"}">Optimal-Locking</button>
            <button type="button" role="tab" id="hist-tab-leaderboard" class="gd-subtab" data-hist-sub="leaderboard" aria-selected="${hSub === "leaderboard"}" tabindex="${hSub === "leaderboard" ? "0" : "-1"}">Leaderboard &amp; H2H</button>
          </div>

          <div role="tabpanel" id="hist-panel-trends" class="subdeck-panel" aria-labelledby="hist-tab-trends"${hSub === "trends" ? "" : " hidden"}>
            <div class="chart-card">
              <div class="control-bar">
                <span class="section-title">Historical Trajectory</span>
                <select id="hist-metric-sel" class="st-preset-select">
                  <option value="cum_allplay_pct"${state.histMetric === "cum_allplay_pct" ? " selected" : ""}>Cumulative All-Play Win%</option>
                  <option value="cum_power_rank"${state.histMetric === "cum_power_rank" ? " selected" : ""}>Historical Power Rank (1 = Best)</option>
                  <option value="cum_opt_allplay_pct"${state.histMetric === "cum_opt_allplay_pct" ? " selected" : ""}>Optimal-Locking All-Play Win%</option>
                  <option value="cum_opt_power_rank"${state.histMetric === "cum_opt_power_rank" ? " selected" : ""}>Optimal-Locking Power Rank (1 = Best)</option>
                  <option value="points"${state.histMetric === "points" ? " selected" : ""}>Weekly FPTS Scored</option>
                  <option value="oracle_vs_actual"${state.histMetric === "oracle_vs_actual" ? " selected" : ""}>Actual vs Starter &amp; Full-Roster Max (${escapeHtml(state.user)})</option>
                  <option value="full_slot_equiv"${state.histMetric === "full_slot_equiv" ? " selected" : ""}>Normalized FPTS (9-Slot Equiv)</option>
                  <option value="rolling_3wk_fpts"${state.histMetric === "rolling_3wk_fpts" ? " selected" : ""}>3-Week Rolling Avg FPTS</option>
                </select>
              </div>
              <div id="hist-traj-chart" class="chart-box"></div>
            </div>

            <div class="two-col">
              <div class="chart-card" style="margin-bottom:0;">
                <div class="control-bar">
                  <div class="segmented" id="hist-quad-seg">
                    ${hasLi ? `<button type="button" class="seg-btn${state.histQuadMode === "skill" ? " active" : ""}" data-q="skill">Lock-In Skill vs Ceiling</button>` : ""}
                    <button type="button" class="seg-btn${state.histQuadMode === "vol" || !hasLi ? " active" : ""}" data-q="vol">Scoring vs Volatility</button>
                  </div>
                </div>
                <div id="hist-quad-chart" class="chart-box"></div>
              </div>
              <div class="chart-card" style="margin-bottom:0;">
                <div id="hist-luck-chart" class="chart-box"></div>
              </div>
            </div>
          </div>

          <div role="tabpanel" id="hist-panel-optimal" class="subdeck-panel" aria-labelledby="hist-tab-optimal"${hSub === "optimal" ? "" : " hidden"}>
            <div class="section-header" style="margin-bottom:8px;">
              <div>
                <div class="section-title">Standings If Everyone Locked Optimally</div>
                <div class="section-sub">Re-simulates every week &amp; H2H matchup under hindsight optimal Lock-In choices (bipartite slot constraints enforced)</div>
              </div>
              <div class="segmented" id="hist-opt-mode-seg">
                <button type="button" class="seg-btn${state.optRankMode === "roster" ? " active" : ""}" data-m="roster">Full Roster + Slots (Incl. Bench)</button>
                <button type="button" class="seg-btn${state.optRankMode === "starters" ? " active" : ""}" data-m="starters">Starters Only (Game-Picking)</button>
              </div>
            </div>
            <div id="hist-optimal-table"></div>
          </div>

          <div role="tabpanel" id="hist-panel-leaderboard" class="subdeck-panel" aria-labelledby="hist-tab-leaderboard"${hSub === "leaderboard" ? "" : " hidden"}>
            <div class="section-header" style="margin-bottom:8px;">
              <div>
                <div class="section-title">Holistic Manager Leaderboard</div>
                <div class="section-sub">Click any header to sort • Toggle All Columns for all 35 historical, slot-max &amp; Lock-In Skill metrics</div>
              </div>
            </div>
            <div id="hist-leaderboard-table"></div>

            <details class="pro-details" id="hist-heatmap-details" style="margin-top:12px;">
              <summary>🔥 Round-Robin Head-to-Head Win% Matrix</summary>
              <div class="pro-details-body">
                <div class="control-bar" style="margin-bottom:8px;">
                  <span class="section-sub">Compare actual pairwise win rates against Optimal-Locking hypotheticals</span>
                  <div class="segmented" id="hist-matrix-seg">
                    <button type="button" class="seg-btn${state.histMatrixMode === "actual" ? " active" : ""}" data-mat="actual">Actual Locks</button>
                    <button type="button" class="seg-btn${state.histMatrixMode === "optimal" ? " active" : ""}" data-mat="optimal">Optimal Roster Locks</button>
                  </div>
                </div>
                <div id="hist-heatmap-chart" class="chart-box"></div>
              </div>
            </details>
          </div>
        </div>
      ` : ""}
      ${renderMethodologyHtml("history")}
    `;

    view.querySelectorAll("#hist-season-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.histSeason = b.dataset.s;
        loadHistory(false);
      });
    });
    document.getElementById("hist-po-cb").addEventListener("change", (e) => {
      state.histPlayoffs = e.target.checked;
      loadHistory(false);
    });
    const histCopyBtn = document.getElementById("hist-copy-summary-btn");
    if (histCopyBtn && sum.length) {
      histCopyBtn.addEventListener("click", async () => {
        const lines = [`Manager History (${state.histSeason}${state.histPlayoffs ? " + Playoffs" : ""}) — Top 5 All-Play:`];
        [...sum].sort((a, b) => Number(a.allplay_rank) - Number(b.allplay_rank)).slice(0, 5).forEach((r) => {
          const sk = r.lockin_grade ? ` · Skill ${r.lockin_grade}` : "";
          lines.push(`#${r.allplay_rank} ${r.manager} · AP ${Number(r.allplay_win_pct).toFixed(1)}% · H2H ${r.h2h_record} · Luck ${r.schedule_luck_wins >= 0 ? "+" : ""}${Number(r.schedule_luck_wins).toFixed(2)}W${sk}`);
        });
        try {
          await navigator.clipboard.writeText(lines.join("\n"));
          showToast("History summary copied.");
        } catch (_) {
          showToast("Could not copy to clipboard.", true);
        }
      });
    }

    if (!sum.length) return;

    const metricSel = document.getElementById("hist-metric-sel");
    metricSel.addEventListener("change", () => {
      state.histMetric = metricSel.value;
      Charts.plotHistoryTrajectory("hist-traj-chart", data.weekly, state.histMetric, state.user);
    });
    view.querySelectorAll("#hist-quad-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.histQuadMode = b.dataset.q;
        view.querySelectorAll("#hist-quad-seg .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        Charts.plotHistoryQuadrant("hist-quad-chart", sum, state.histQuadMode);
      });
    });

    function paintTrendsCharts() {
      Charts.plotHistoryTrajectory("hist-traj-chart", data.weekly, state.histMetric, state.user);
      Charts.plotHistoryQuadrant("hist-quad-chart", sum, hasLi ? state.histQuadMode : "vol");
      Charts.plotHistoryLuck("hist-luck-chart", sum);
    }

    function paintHeatmap() {
      const mData = state.histMatrixMode === "optimal" && data.opt_matrix?.managers?.length
        ? data.opt_matrix
        : data.matrix;
      Charts.plotHistoryHeatmap("hist-heatmap-chart", mData);
    }

    const hmDetails = document.getElementById("hist-heatmap-details");
    if (hmDetails) {
      hmDetails.addEventListener("toggle", () => {
        if (hmDetails.open) {
          requestAnimationFrame(() => paintHeatmap());
        }
      });
    }
    view.querySelectorAll("#hist-matrix-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.histMatrixMode = b.dataset.mat;
        view.querySelectorAll("#hist-matrix-seg .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        paintHeatmap();
      });
    });

    wireSubDeck(view, "data-hist-sub", "hist-panel-", "histSubTab", (sub) => {
      if (sub === "trends") {
        paintTrendsCharts();
      } else if (sub === "leaderboard" && hmDetails && hmDetails.open) {
        paintHeatmap();
      }
    });
    if (hSub === "trends") {
      paintTrendsCharts();
    }

    function paintOptimalStandings() {
      const isFull = state.optRankMode === "roster";
      const mapped = sum.map((r) => ({
        ...r,
        _opt_rank: isFull ? r.opt_allplay_rank : r.st_opt_allplay_rank,
        _opt_shift: isFull ? r.opt_rank_delta : r.st_opt_rank_delta,
        _opt_h2h: isFull ? r.opt_h2h_record : r.st_opt_h2h_record,
        _opt_ap_pct: isFull ? r.opt_allplay_win_pct : r.st_opt_allplay_win_pct,
        _opt_avg: isFull ? r.avg_roster_oracle_max : r.avg_oracle_max,
      }));
      renderTable({
        container: "#hist-optimal-table",
        rows: mapped,
        defaultSort: { key: "_opt_rank", asc: true },
        searchable: false,
        columns: [
          { key: "_opt_rank", label: "Opt #", type: "rank", grad: "rev", help: "Rank if every manager locked optimally each week" },
          { key: "allplay_rank", label: "Act #", type: "rank", help: "Actual All-Play rank" },
          { key: "_opt_shift", label: "Shift", type: "num", signed: true, decimals: 0, grad: "div", help: "Actual Rank minus Optimal Rank (+ = team improves under optimal locking; - = outperformed roster ceiling)" },
          { key: "manager", label: "Manager", type: "player", pinned: true, help: "Sleeper manager" },
          { key: "_opt_h2h", label: "Opt H2H", type: "code", sortType: "record", help: "H2H W-L if both sides locked optimally against actual opponents" },
          { key: "h2h_record", label: "Act H2H", type: "code", sortType: "record", help: "Actual H2H W-L record" },
          { key: "_opt_ap_pct", label: "Opt AP%", type: "bar", barMax: 100, suffix: "%", decimals: 1, help: "Round-Robin All-Play Win% under optimal locking" },
          { key: "allplay_win_pct", label: "Act AP%", type: "pct", decimals: 1, help: "Actual Round-Robin All-Play Win%" },
          { key: "_opt_avg", label: "Opt Avg", type: "num", decimals: 1, grad: "seq", help: "Mean weekly Oracle ceiling (Full-Roster+Slots vs Starters-Only)" },
          { key: "avg_fpts", label: "Act Avg", type: "num", decimals: 1, grad: "seq", help: "Mean actual weekly FPTS scored" },
          { key: "pts_left_per_wk", label: "Timing Left", type: "num", decimals: 1, grad: "rev", help: "Weekly points left by locking suboptimal games among started players" },
          { key: "bench_swap_left_wk", label: "Bench Left", type: "num", decimals: 1, grad: "rev", help: "Extra weekly points left on the bench via legal positional lineup swaps" },
          { key: "roster_capture_pct", label: "Full Cap%", type: "pct", decimals: 1, grad: "seq", help: "Actual weekly FPTS divided by Full-Roster Slot-Constrained Max %" },
        ],
        legend: [
          ["Full Roster + Slots", "Uses Hungarian bipartite matching across ALL starters + bench enforcing league slots (PG, SG, G, SF, PF, F, C, UTIL, UTIL)"],
          ["Starters Only", "Locks each already-started player's best NBA game of the week (isolates pure Lock-In timing)"],
          ["Shift", "Actual Rank minus Optimal Rank (+ climbs with optimal locks; - drops when peers unlock hidden ceiling)"],
          ["Timing Left vs Bench Left", "Points missed on started players' games vs legal bench-player upgrades under slot rules"],
        ],
        colorKey: "Emerald/Rose on Shift (+ moves up if optimal, - outperformed ceiling); Blue → Emerald = top Opt #/Opt Avg/Full Cap% (lower Left is better).",
      });
    }
    paintOptimalStandings();
    view.querySelectorAll("#hist-opt-mode-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.optRankMode = b.dataset.m;
        view.querySelectorAll("#hist-opt-mode-seg .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        paintOptimalStandings();
      });
    });

    renderTable({
      container: "#hist-leaderboard-table",
      rows: sum,
      defaultSort: { key: "allplay_rank", asc: true },
      searchPlaceholder: "Filter manager...",
      allColsLabel: "All 35 Stats Columns",
      columns: [
        { key: "allplay_rank", label: "#", type: "rank", grad: "rev", help: "Round-Robin All-Play rank (#1 = best vs every opponent weekly)" },
        { key: "manager", label: "Manager", type: "player", pinned: true, help: "Sleeper manager" },
        { key: "h2h_record", label: "H2H", type: "code", sortType: "record", help: "Actual Head-to-Head record" },
        { key: "allplay_record", label: "All-Play", type: "code", sortType: "record", help: "Round-robin record vs every other manager each week" },
        { key: "allplay_win_pct", label: "AP %", type: "bar", barMax: 100, suffix: "%", decimals: 1, help: "Schedule-neutral All-Play win percentage" },
        { key: "schedule_luck_wins", label: "Luck", type: "num", signed: true, decimals: 2, grad: "div", help: "Actual H2H wins minus Expected wins from All-Play %" },
        { key: "avg_fpts", label: "Avg", type: "num", decimals: 1, grad: "seq", help: "Mean actual weekly FPTS" },
        { key: "std_fpts", label: "SD", type: "num", decimals: 1, help: "Weekly standard deviation (volatility)" },
        { key: "norm_weekly_fpts", label: "Norm 9", type: "num", decimals: 1, grad: "seq", help: "Weekly points normalized to 9 active starter slots" },
        { key: "avg_oracle_max", label: "Oracle", type: "num", decimals: 1, grad: "seq", help: "Theoretical Max if locking every starter's best game" },
        { key: "oracle_capture_pct", label: "Cap %", type: "pct", decimals: 1, grad: "seq", help: "Actual weekly FPTS / Theoretical Oracle Max %" },
        { key: "skill_vs_passive_wk", label: "vs Pass", type: "num", signed: true, decimals: 1, grad: "div", help: "Weekly points gained over passively taking last game" },
        { key: "lockin_grade", label: "Skill", type: "badge", sortType: "grade", help: "Peer-relative Lock-In skill letter grade" },
        // Expanded columns
        { key: "weeks_played", label: "Wks", type: "rank", optional: true, help: "Completed weeks included" },
        { key: "h2h_win_pct", label: "H2H %", type: "pct", decimals: 1, optional: true, grad: "seq", help: "Actual H2H win%" },
        { key: "expected_h2h_wins", label: "Exp W", type: "num", decimals: 1, optional: true, grad: "seq", help: "Expected wins given All-Play %" },
        { key: "cv_pct", label: "CV %", type: "pct", decimals: 1, optional: true, help: "Coefficient of variation (SD / Avg)" },
        { key: "avg_active_slots", label: "Slots", type: "num", decimals: 1, optional: true, grad: "seq", help: "Avg active starter slots per week" },
        { key: "fpts_per_slot", label: "/Slot", type: "num", decimals: 1, optional: true, grad: "seq", help: "Points per active starter slot" },
        { key: "avg_nba_games_wk", label: "NBA G", type: "num", decimals: 1, optional: true, grad: "seq", help: "Avg eligible NBA games across starters weekly" },
        { key: "fpts_per_nba_game", label: "/NBA G", type: "num", decimals: 1, optional: true, grad: "seq", help: "Locked FPTS per eligible NBA game" },
        { key: "pts_left_per_wk", label: "Left", type: "num", decimals: 1, optional: true, grad: "rev", help: "Weekly points left on the table vs Oracle Max (lower = better)" },
        { key: "lockin_skill_pct", label: "Skill %", type: "pct", decimals: 1, optional: true, grad: "seq", help: "Fraction of Oracle-vs-Passive upside captured" },
        { key: "perfect_lock_pct", label: "Perf %", type: "pct", decimals: 0, optional: true, grad: "seq", help: "% of starter-weeks locking player's #1 game" },
        { key: "dud_trap_pct", label: "Dud %", type: "pct", decimals: 0, optional: true, grad: "rev", help: "% of multi-game weeks locking worst game (lower = better)" },
        { key: "lineup_eff_pct", label: "Eff %", type: "pct", decimals: 1, optional: true, grad: "seq", help: "Starter lineup selection efficiency vs bench" },
        { key: "high_week", label: "Best", type: "num", decimals: 1, optional: true, grad: "seq", help: "Highest single-week score" },
        { key: "low_week", label: "Worst", type: "num", decimals: 1, optional: true, grad: "seq", help: "Lowest single-week score" },
        { key: "weekly_highs", label: "#1s", type: "rank", optional: true, grad: "seq", help: "Weeks leading the league in scoring" },
        { key: "avg_roster_oracle_max", label: "Full Max", type: "num", decimals: 1, optional: true, grad: "seq", help: "Slot-constrained optimal weekly max across all starters + bench" },
        { key: "bench_swap_left_wk", label: "Bench Left", type: "num", decimals: 1, optional: true, grad: "rev", help: "Extra weekly pts left on bench (lower = better)" },
        { key: "opt_allplay_rank", label: "Opt #", type: "rank", optional: true, grad: "rev", help: "Optimal-locking All-Play rank" },
        { key: "opt_allplay_win_pct", label: "Opt AP%", type: "pct", decimals: 1, optional: true, grad: "seq", help: "Optimal-locking All-Play Win%" },
        { key: "opt_h2h_record", label: "Opt H2H", type: "code", sortType: "record", optional: true, help: "Optimal-locking H2H record" },
        { key: "opt_rank_delta", label: "Shift", type: "num", signed: true, decimals: 0, optional: true, grad: "div", help: "Actual Rank minus Optimal Rank" },
      ],
      legend: [
        ["AP % & Luck", "All-Play Win% = schedule-free strength vs every team weekly; Luck = Actual W minus Expected W"],
        ["Oracle & Cap %", "Theoretical Max if locking every starter's highest-scoring game, and Actual / Oracle %"],
        ["vs Pass & Left", "Points gained over passively taking each starter's final game; Left = missed Oracle pts/wk"],
        ["Perf % & Dud %", "% of starter-weeks hitting the true #1 game vs locking the worst game of the week"],
      ],
      colorKey: "Emerald/Rose = positive vs negative Luck & Skill +/wk; Blue → Emerald = stronger averages & Capture % (reversed for #, Left & Dud %).",
    });
  }

  // ------------------------------------------------------------------ TAB 7: DRAFT & ADP ANALYZER
  async function loadDraft(force = false, opts = {}) {
    const key = `draft:${state.leagueId}`;
    if (!force && state.cache[key]) {
      renderDraft(state.cache[key]);
      return;
    }
    setSkeleton("draft");
    const q = qs({ league_id: state.leagueId });
    const data = await apiGet(`/api/draft?${q}`, opts);
    state.cache[key] = data;
    renderDraft(data);
  }

  function renderDraft(data) {
    const view = document.getElementById("view-draft");
    const picks = data.picks || [];
    if (!picks.length) {
      view.innerHTML = `<div class="glass-card muted">No completed draft found for this Sleeper league.</div>`;
      return;
    }
    const grades = data.team_grades || [];
    const mg = grades.find((g) => g.manager === state.user);
    const repLevel = data.summary?.replacement_weekly_ev ?? 18.5;

    const dSub = ["cards", "picks", "gems"].includes(state.draftSubTab) ? state.draftSubTab : "cards";

    view.innerHTML = `
      ${mg ? `
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-lbl">Combined Draft Grade</div>
            <div class="kpi-val kpi-cyan">${escapeHtml(mg.grade)} <span style="font-size:15px;">(#${mg.draft_rank})</span></div>
            <div class="kpi-sub">WAR Surplus: ${mg.combined_surplus_fpts >= 0 ? "+" : ""}${Number(mg.combined_surplus_fpts).toFixed(1)}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-lbl">Healthy Talent Grade</div>
            <div class="kpi-val kpi-pos">${escapeHtml(mg.healthy_grade)}</div>
            <div class="kpi-sub">${mg.healthy_surplus_wk_avg >= 0 ? "+" : ""}${Number(mg.healthy_surplus_wk_avg).toFixed(2)} FPTS/wk</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-lbl">Roster Availability</div>
            <div class="kpi-val">${Number(mg.avg_availability_pct).toFixed(1)}%</div>
            <div class="kpi-sub">Injury Drag: ${Number(mg.total_injury_drag_fpts).toFixed(1)}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-lbl">Best Combined Steal</div>
            <div class="kpi-val" style="font-size:17px;">${escapeHtml((mg.best_steal || "").split(" (")[0])}</div>
            <div class="kpi-sub">${escapeHtml(((mg.best_steal || "").split(" (")[1] || "").replace(")", ""))}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-lbl">Best When Healthy</div>
            <div class="kpi-val" style="font-size:17px;">${escapeHtml((mg.healthiest_hit || "").split(" (")[0])}</div>
            <div class="kpi-sub">${escapeHtml(((mg.healthiest_hit || "").split(" (")[1] || "").replace(")", ""))}</div>
          </div>
        </div>` : ""}

      <div class="control-bar" style="margin-bottom:8px;">
        <div class="segmented" id="draft-lens-seg">
          <button type="button" class="seg-btn${state.draftLens === "combined" ? " active" : ""}" data-l="combined">Combined WAR</button>
          <button type="button" class="seg-btn${state.draftLens === "healthy" ? " active" : ""}" data-l="healthy">Healthy Talent Only</button>
          <button type="button" class="seg-btn${state.draftLens === "raw" ? " active" : ""}" data-l="raw">Raw Total</button>
        </div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <span class="section-sub">Waiver R = <b class="mono">${Number(repLevel).toFixed(1)}/wk</b></span>
          <button type="button" class="btn btn-xs btn-ghost" id="draft-copy-summary-btn">Copy Summary</button>
        </div>
      </div>
      ${grades.length ? `<div class="dossier-chip-strip" aria-label="Open manager draft dossier">${grades.slice(0, 10).map((g) => `<button type="button" class="dossier-mini-chip" data-dossier-manager="${escapeHtml(g.manager)}"><span class="mono">#${g.draft_rank}</span> ${escapeHtml(g.manager)} <b>${escapeHtml(g.grade)}</b></button>`).join("")}</div>` : ""}

      <div class="gd-subdeck">
        <div class="subdeck-tabs-3" role="tablist" aria-label="Draft & ADP sections">
          <button type="button" role="tab" id="draft-tab-cards" class="gd-subtab" data-draft-sub="cards" aria-selected="${dSub === "cards"}" tabindex="${dSub === "cards" ? "0" : "-1"}">Report Cards</button>
          <button type="button" role="tab" id="draft-tab-picks" class="gd-subtab" data-draft-sub="picks" aria-selected="${dSub === "picks"}" tabindex="${dSub === "picks" ? "0" : "-1"}">Picks <span class="gd-tab-cnt muted">${picks.length}</span></button>
          <button type="button" role="tab" id="draft-tab-gems" class="gd-subtab" data-draft-sub="gems" aria-selected="${dSub === "gems"}" tabindex="${dSub === "gems" ? "0" : "-1"}">Gems &amp; Rounds</button>
        </div>

        <div role="tabpanel" id="draft-panel-cards" class="subdeck-panel" aria-labelledby="draft-tab-cards"${dSub === "cards" ? "" : " hidden"}>
          <div class="two-col" style="margin-bottom:14px;">
            <div class="chart-card" style="margin-bottom:0;"><div id="draft-quad-chart" class="chart-box"></div></div>
            <div class="chart-card" style="margin-bottom:0;">
              <div class="control-bar" style="margin-bottom:4px;">
                <div class="segmented" id="draft-x-seg">
                  <button type="button" class="seg-btn${state.draftCurveX === "pick" ? " active" : ""}" data-x="pick">Draft Pick #</button>
                  <button type="button" class="seg-btn${state.draftCurveX === "adp" ? " active" : ""}" data-x="adp">Sleeper ADP</button>
                </div>
              </div>
              <div id="draft-curve-chart" class="chart-box"></div>
            </div>
          </div>
          <div class="section-header" style="margin-bottom:8px;">
            <div class="section-title">Manager Draft Report Cards</div>
          </div>
          <div id="draft-grades-table"></div>
        </div>

        <div role="tabpanel" id="draft-panel-picks" class="subdeck-panel" aria-labelledby="draft-tab-picks"${dSub === "picks" ? "" : " hidden"}>
          <div class="section-header" style="margin-bottom:8px;">
            <div>
              <div class="section-title">Pick-by-Pick Draft &amp; ADP Explorer</div>
              <div class="section-sub">Click any header to sort, or choose a preset • Includes Round.Pick notation (e.g. 1.9)</div>
            </div>
          </div>
          <div id="draft-picks-table"></div>
        </div>

        <div role="tabpanel" id="draft-panel-gems" class="subdeck-panel" aria-labelledby="draft-tab-gems"${dSub === "gems" ? "" : " hidden"}>
          <div class="two-col-wide">
            <div>
              <div class="section-header" style="margin-top:0;margin-bottom:8px;"><div class="section-title">Top Undrafted Waiver Gems</div></div>
              <div id="draft-undrafted-table"></div>
            </div>
            <div>
              <div class="section-header" style="margin-top:0;margin-bottom:8px;"><div class="section-title">Round-by-Round Value</div></div>
              <div id="draft-round-table"></div>
            </div>
          </div>
        </div>
      </div>
      ${renderMethodologyHtml("draft")}
    `;

    function paintDraftCharts() {
      Charts.plotDraftQuadrant("draft-quad-chart", picks);
      Charts.plotDraftCurve("draft-curve-chart", picks, state.draftLens, state.draftCurveX);
    }

    wireSubDeck(view, "data-draft-sub", "draft-panel-", "draftSubTab", (sub) => {
      if (sub === "cards") paintDraftCharts();
    });
    if (dSub === "cards") {
      paintDraftCharts();
    }

    const draftCopyBtn = document.getElementById("draft-copy-summary-btn");
    if (draftCopyBtn) {
      draftCopyBtn.addEventListener("click", async () => {
        const lines = [`Draft Grades (Replacement R = ${Number(repLevel).toFixed(1)}/wk) — Top 5:`];
        [...grades].sort((a, b) => Number(a.draft_rank) - Number(b.draft_rank)).slice(0, 5).forEach((g) => {
          lines.push(`#${g.draft_rank} ${g.manager} · ${g.grade} (Healthy ${g.healthy_grade}) · WAR ${g.combined_surplus_fpts >= 0 ? "+" : ""}${Number(g.combined_surplus_fpts).toFixed(1)}`);
        });
        try {
          await navigator.clipboard.writeText(lines.join("\n"));
          showToast("Draft summary copied.");
        } catch (_) {
          showToast("Could not copy to clipboard.", true);
        }
      });
    }

    renderTable({
      container: "#draft-grades-table",
      rows: grades,
      defaultSort: { key: "draft_rank", asc: true },
      searchable: false,
      columns: [
        { key: "draft_rank", label: "#", type: "rank", grad: "rev", help: "Draft rank by Combined Replacement-Adjusted WAR" },
        { key: "manager", label: "Manager", type: "player", pinned: true, help: "Drafting manager" },
        { key: "grade", label: "Grade", type: "badge", sortType: "grade", help: "Overall draft grade (Combined WAR)" },
        { key: "healthy_grade", label: "Healthy", type: "badge", sortType: "grade", help: "Talent-only draft grade ignoring missed injury games" },
        { key: "combined_surplus_fpts", label: "WAR +/-", type: "num", signed: true, decimals: 1, grad: "div", help: "Cumulative replacement-adjusted surplus vs draft curve" },
        { key: "healthy_surplus_wk_avg", label: "Hlth/wk", type: "num", signed: true, decimals: 2, grad: "div", help: "Average healthy weekly surplus vs pick curve" },
        { key: "avg_availability_pct", label: "Avail %", type: "bar", barMax: 100, suffix: "%", decimals: 0, help: "Average % of weeks drafted players played" },
        { key: "total_injury_drag_fpts", label: "Inj Drag", type: "num", signed: true, decimals: 1, grad: "div", help: "Opportunity cost FPTS lost to injuries above replacement" },
        { key: "hit_rate_pct", label: "Hit %", type: "pct", decimals: 0, grad: "seq", help: "% of picks delivering >= 0 Combined surplus" },
        { key: "best_steal", label: "Best Steal", type: "text", help: "Top surplus pick in draft" },
        { key: "biggest_bust", label: "Biggest Miss", type: "text", help: "Largest WAR deficit pick" },
      ],
      legend: [
        ["Grade vs Healthy", "Combined WAR backfills missed weeks with replacement R so healthy talent & injury durability are separated"],
        ["Inj Drag", "Cumulative FPTS above replacement forfeited while drafted players missed weeks"],
      ],
      colorKey: "Emerald/Rose = positive vs negative WAR & Injury Drag; Blue → Emerald = Hit % and top # rank.",
    });

    function paintPickExplorer() {
      const lensCols = state.draftLens === "combined"
        ? ["actual_rank_combined", "rank_vs_adp_combined", "rank_vs_pick_combined", "combined_surplus_fpts"]
        : (state.draftLens === "healthy"
          ? ["actual_rank_healthy", "rank_vs_adp_healthy", "rank_vs_pick_healthy", "healthy_surplus_wk"]
          : ["actual_rank_lockin", "rank_vs_adp_raw", "rank_vs_pick_raw", "raw_total_surplus_fpts"]);

      const mappedPicks = picks.map((r) => ({
        ...r,
        lens_rank: r[lensCols[0]],
        lens_vs_adp: r[lensCols[1]],
        lens_vs_pick: r[lensCols[2]],
        lens_surplus: r[lensCols[3]],
      }));

      const managers = [...new Set(mappedPicks.map((r) => r.drafted_by))].sort();
      const verdicts = [...new Set(mappedPicks.map((r) => r.verdict))].sort();

      renderTable({
        container: "#draft-picks-table",
        rows: mappedPicks,
        searchPlaceholder: "Search player, team, manager...",
        allColsLabel: "All 20 Draft Columns",
        filters: [
          { key: "drafted_by", label: "Manager", options: managers },
          { key: "verdict", label: "Verdict", options: verdicts },
        ],
        presets: [
          { label: "ADP Order (Default)", key: "adp_std", asc: true },
          { label: "Draft Pick Order", key: "pick_no", asc: true },
          { label: "Actual Rank Now (Best)", key: "lens_rank", asc: true },
          { label: "Biggest Risers vs ADP (+)", key: "lens_vs_adp", asc: false },
          { label: "Biggest Fallers vs ADP (-)", key: "lens_vs_adp", asc: true },
          { label: "Biggest Steals vs Pick (+)", key: "lens_surplus", asc: false },
          { label: "Biggest Misses vs Pick (-)", key: "lens_surplus", asc: true },
        ],
        columns: [
          { key: "adp_std", label: "ADP", type: "num", decimals: 1, grad: "rev", help: "Sleeper preseason redraft ADP" },
          { key: "lens_rank", label: "Rank", type: "rank", grad: "rev", help: "Actual season rank under active Evaluation Lens" },
          { key: "lens_vs_adp", label: "vs ADP", type: "num", signed: true, decimals: 1, grad: "div", help: "ADP minus Actual Rank (+ = outperforming ADP)" },
          { key: "pick_no", label: "Pick", type: "rank", grad: "rev", help: "Overall league draft pick number" },
          { key: "round_pick", label: "Rd.Pk", type: "code", sortType: "round_pick", help: "Round.Pick slot (e.g. 1.9 = Round 1 Pick 9)" },
          { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true, help: "Drafted player & NBA team" },
          { key: "drafted_by", label: "Drafted By", type: "text", help: "Manager who drafted this player" },
          { key: "availability_pct", label: "Avail %", type: "bar", barMax: 100, suffix: "%", decimals: 0, help: "% of league weeks played" },
          { key: "healthy_weekly_avg", label: "Hlth/wk", type: "num", decimals: 1, grad: "seq", help: "Weekly Lock-In average when active" },
          { key: "lens_surplus", label: "Surplus", type: "num", signed: true, decimals: 1, grad: "div", help: "Surplus vs expected pick curve under active Lens" },
          { key: "verdict", label: "Verdict", type: "badge", minWidth: 185, idealWidth: 208, maxWidth: 245, help: "Diagnosis separating talent from injury drag" },
          // Optional expanded
          { key: "current_owner", label: "Owner", type: "text", optional: true, help: "Current roster holder (or Waivers)" },
          { key: "draft_vs_adp", label: "Pick vs ADP", type: "num", signed: true, decimals: 1, optional: true, grad: "div", help: "Pick # minus ADP (+ = fell in draft)" },
          { key: "lens_vs_pick", label: "vs Pick", type: "num", signed: true, decimals: 1, optional: true, grad: "div", help: "Pick # minus Actual Rank (+ = beat draft slot)" },
          { key: "games_played", label: "GP", type: "rank", optional: true, grad: "seq", help: "NBA games played this season" },
          { key: "avg_fpts", label: "Avg FPTS", type: "num", decimals: 1, optional: true, grad: "seq", help: "Per-game fantasy average" },
          { key: "preseason_proj_fpts", label: "Proj", type: "num", decimals: 1, optional: true, grad: "seq", help: "Preseason projected FPTS" },
          { key: "healthy_surplus_wk", label: "Hlth +/-", type: "num", signed: true, decimals: 1, optional: true, grad: "div", help: "Healthy weekly surplus vs pick curve" },
          { key: "injury_drag_fpts", label: "Inj Drag", type: "num", signed: true, decimals: 1, optional: true, grad: "div", help: "FPTS missed above replacement R due to absences" },
          { key: "combined_surplus_fpts", label: "WAR +/-", type: "num", signed: true, decimals: 1, optional: true, grad: "div", help: "Combined replacement-adjusted surplus vs pick curve" },
        ],
        legend: [
          ["vs ADP / vs Pick", "How many spots a player outperformed (+) or fell behind (-) draft expectations"],
          ["Rd.Pk", "Draft round and pick-in-round (e.g. 2.4 = Round 2, Pick 4)"],
          ["Verdict", "Distinguishes healthy Elite Steals/Hits from Injured Talent vs Talent Misses"],
        ],
        colorKey: "Emerald/Rose = positive vs negative surplus & ADP/Pick deltas; Blue → Emerald = higher Healthy/wk & lower Rank/ADP.",
      });
    }

    view.querySelectorAll("#draft-lens-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.draftLens = b.dataset.l;
        view.querySelectorAll("#draft-lens-seg .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        Charts.plotDraftCurve("draft-curve-chart", picks, state.draftLens, state.draftCurveX);
        paintPickExplorer();
      });
    });
    view.querySelectorAll("#draft-x-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.draftCurveX = b.dataset.x;
        view.querySelectorAll("#draft-x-seg .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
        Charts.plotDraftCurve("draft-curve-chart", picks, state.draftLens, state.draftCurveX);
      });
    });
    paintPickExplorer();

    renderTable({
      container: "#draft-undrafted-table",
      rows: data.undrafted || [],
      defaultSort: { key: "total_lockin_fpts", asc: false },
      searchable: false,
      columns: [
        { key: "player_name", label: "Player", type: "player", teamKey: "team", pinned: true, help: "Undrafted breakout player" },
        { key: "current_owner", label: "Owner", type: "text", help: "Current holder (or Waivers)" },
        { key: "games_played", label: "GP", type: "rank", grad: "seq", help: "Games played" },
        { key: "avg_fpts", label: "Avg", type: "num", decimals: 1, grad: "seq", help: "Per-game average" },
        { key: "weekly_lockin_avg", label: "Wk Lock", type: "num", decimals: 1, grad: "seq", help: "Weekly best-game average" },
        { key: "total_lockin_fpts", label: "Tot Lock", type: "num", decimals: 1, grad: "seq", help: "Cumulative Lock-In total" },
        { key: "lockin_war", label: "WAR", type: "num", decimals: 1, grad: "seq", help: "Lock-In value above replacement" },
        { key: "actual_rank_lockin", label: "Rank", type: "rank", grad: "rev", help: "Overall Lock-In rank" },
      ],
    });

    renderTable({
      container: "#draft-round-table",
      rows: data.round_summary || [],
      defaultSort: { key: "round", asc: true },
      searchable: false,
      columns: [
        { key: "round", label: "Round", type: "rank", format: (v) => (v != null ? `Round ${v}` : "—"), minWidth: 74, idealWidth: 82, help: "Draft round" },
        { key: "picks", label: "Picks", type: "rank", help: "Picks in round" },
        { key: "avg_availability_pct", label: "Avail %", type: "pct", decimals: 1, grad: "seq", help: "Mean availability %" },
        { key: "avg_healthy_weekly", label: "Hlth/wk", type: "num", decimals: 2, grad: "seq", help: "Mean healthy Lock-In weekly average" },
        { key: "avg_effective_total", label: "Eff Tot", type: "num", decimals: 1, grad: "seq", help: "Mean replacement-adjusted total FPTS" },
        { key: "hit_rate_pct", label: "Hit %", type: "pct", decimals: 1, grad: "seq", help: "% of picks beating curve" },
      ],
    });
  }

  // ------------------------------------------------------------------ TAB 8: MODEL LAB
  async function loadBacktest(force = false, opts = {}) {
    if (!force && state.cache.backtest) {
      renderBacktest(state.cache.backtest);
      return;
    }
    setSkeleton("backtest");
    const data = await apiGet("/api/backtest", opts);
    state.cache.backtest = data;
    renderBacktest(data);
  }

  function renderBacktest(rep) {
    const view = document.getElementById("view-backtest");
    if (!rep.ready) {
      view.innerHTML = `
        <div class="glass-card">
          <div class="section-title" style="margin-bottom:8px;">Walk-Forward Backtest Report Not Generated Yet</div>
          <button class="btn btn-primary" id="run-bt-btn">🔄 Run Walk-Forward Backtest</button>
        </div>`;
      const btBtn = document.getElementById("run-bt-btn");
    if (btBtn) {
      if (IS_STATIC) {
        btBtn.disabled = true;
        btBtn.title = "Re-running walk-forward backtest requires local Python runtime (`sleeper-lockin backtest`)";
      } else {
        btBtn.addEventListener("click", triggerBacktestRun);
      }
    }
      return;
    }
    const m = rep.metrics || {};
    const pol = rep.lockin_policy || {};
    const sc = rep.sim_config || state.simConfig || {};
    if (rep.sim_config) state.simConfig = { ...state.simConfig, ...rep.sim_config };
    const maeKey = m.v6_mae !== undefined ? "v6_mae" : "v5_mae";
    const dpKey = pol.v6_dp_fpts !== undefined ? "v6_dp_fpts" : "v5_dp_fpts";
    const tierRows = (rep.tier_calibration || []).map((r) => ({ ...r, model_mae: r.v6_mae ?? r.v5_mae }));
    const mVer = rep.version || sc.model_version || "v6.2";
    const nFeats = rep.n_features || sc.n_features || 41;
    const nSlotSims = Number(sc.canonical_slot_sims || 2000);
    const nDpSims = Number(sc.dp_sims || 40000);
    const nTrainRows = sc.n_training_rows ? `${Number(sc.n_training_rows).toLocaleString()} boxscores` : "2+ seasons";
    const minImp = Array.isArray(rep.minutes_feature_importance) && rep.minutes_feature_importance.length
      ? rep.minutes_feature_importance
      : (sc.minutes_feature_importance || []);

    view.innerHTML = `
      <div class="section-header">
        <div>
          <div class="section-title">${escapeHtml(mVer)} Model Explainer &amp; Walk-Forward Backtest (${escapeHtml(rep.eval_season)})</div>
          <div class="section-sub">How our 4-stage prediction &amp; simulation engine works — audited chronologically across ${Number(rep.n_eval_games || 0).toLocaleString()} out-of-sample games</div>
        </div>
        <button class="btn btn-primary" id="run-bt-btn">🔄 Re-Run Backtest</button>
      </div>

      <div class="model-specs-bar">
        <span><b>Model:</b> <code>${escapeHtml(mVer)}</code> (${nFeats} causal features · ${escapeHtml(nTrainRows)})</span>
        <span><b>Canonical Matchup Worlds:</b> <code>${nSlotSims.toLocaleString()}</code> correlated full-week sims</span>
        <span><b>Player Lock DP Trials:</b> <code>${nDpSims.toLocaleString()}</code> per player</span>
        <span><b>Feature Sign Key:</b> <span class="kpi-pos">Emerald (+) boosts projection</span> · <span class="kpi-neg">Rose (−) lowers projection</span></span>
      </div>

      <div class="model-pipeline-grid">
        <div class="pipeline-step-card stage-min">
          <div class="pipeline-step-num">Stage 1 · Playing Time</div>
          <div class="pipeline-step-title">Predict Minutes First</div>
          <div class="pipeline-step-desc">A gradient-boosted tree model estimates tonight's minutes using 3g/10g minutes trends, starter rate, rest/B2B fatigue, blowout spread, injury-return ramp, and <b>Same-Position Minutes Vacuum</b> (when teammates at G/F/C are ruled OUT).</div>
          <div class="pipeline-step-tags">
            <span class="badge badge-cyan">Minutes MAE ${Number(m.minutes_mae || 0).toFixed(2)}m</span>
            <span class="badge badge-slate">Positional Wipeouts</span>
          </div>
        </div>
        <div class="pipeline-step-card stage-anc">
          <div class="pipeline-step-num">Stage 2 · Scoring Anchor + Context</div>
          <div class="pipeline-step-title">Minutes × FPTS/Min + Bio</div>
          <div class="pipeline-step-desc">Multiplies <code>Pred Min × FPTS/Min</code> and blends <code>45%→78%</code> (scaling dynamically when same-position teammates sit) with season &amp; 10g baselines, then adjusts for defense, DvP, pace, usage, <b>age×B2B, height/BMI, volatility CV, 3PT &amp; stocks</b>.</div>
          <div class="pipeline-step-tags">
            <span class="badge badge-emerald">FPTS MAE ${Number(m[maeKey]).toFixed(3)}</span>
            <span class="badge badge-slate">Bio &amp; Playstyle</span>
          </div>
        </div>
        <div class="pipeline-step-card stage-q">
          <div class="pipeline-step-num">Stage 3 · Asymmetric Ranges</div>
          <div class="pipeline-step-title">Boom / Bust Quantiles</div>
          <div class="pipeline-step-desc">Separate 16th-percentile (floor) and 84th-percentile (ceiling) trees capture asymmetric boom/bust games instead of a naive bell curve, then calibrate error multipliers per scoring tier via walk-forward folds.</div>
          <div class="pipeline-step-tags">
            <span class="badge badge-cyan">68% Coverage ${Number(m.overall_68_coverage_pct).toFixed(1)}%</span>
            <span class="badge badge-slate">Skew-Matched Draws</span>
          </div>
        </div>
        <div class="pipeline-step-card stage-sim">
          <div class="pipeline-step-num">Stage 4 · Lock-In Optimizer</div>
          <div class="pipeline-step-title">${nSlotSims.toLocaleString()} Correlated Worlds</div>
          <div class="pipeline-step-desc">Simulates both rosters across ${nSlotSims.toLocaleString()} shared game-shock worlds with <b>player-specific play%, age×B2B rest, Markov injury carryover, and in-game early-exit tails</b>, plus staggered tipoffs, bench rescues, and slot collisions.</div>
          <div class="pipeline-step-tags">
            <span class="badge badge-amber">+${Number(pol.edge_vs_naive).toFixed(2)} FPTS/Slot Edge</span>
            <span class="badge badge-emerald">${Number(pol.diff_win_rate_pct).toFixed(1)}% Override Win</span>
          </div>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-lbl">Model MAE vs Season Avg</div>
          <div class="kpi-val kpi-pos">${Number(m[maeKey]).toFixed(3)}</div>
          <div class="kpi-sub">${(m[maeKey] - m.season_avg_mae).toFixed(3)} vs Avg (${Number(m.season_avg_mae).toFixed(3)})</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-lbl">Minutes MAE</div>
          <div class="kpi-val">${Number(m.minutes_mae || 0).toFixed(2)} min</div>
          <div class="kpi-sub">Stage-1 Minutes predictor</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-lbl">68% Conformal Coverage</div>
          <div class="kpi-val kpi-cyan">${Number(m.overall_68_coverage_pct).toFixed(1)}%</div>
          <div class="kpi-sub">Target calibration: ~68.0%</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-lbl">DP Policy FPTS/Slot</div>
          <div class="kpi-val kpi-pos">${Number(pol[dpKey]).toFixed(2)}</div>
          <div class="kpi-sub">+${Number(pol.edge_vs_naive).toFixed(2)} vs Naive Heuristic</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-lbl">Edge vs Passive</div>
          <div class="kpi-val">+${Number(pol.edge_vs_passive).toFixed(2)}</div>
          <div class="kpi-sub">${Number(pol.diff_win_rate_pct).toFixed(1)}% H2H win when differing</div>
        </div>
      </div>

      <div class="two-col" style="margin-bottom:14px;">
        <div class="chart-card" style="margin-bottom:0;"><div id="bt-min-imp-chart" class="chart-box"></div></div>
        <div class="chart-card" style="margin-bottom:0;"><div id="bt-imp-chart" class="chart-box"></div></div>
      </div>
      <div class="section-header" style="margin-top:4px;"><div class="section-title">Tier Calibration Audit</div></div>
      <div id="bt-tier-table"></div>
      ${renderMethodologyHtml("backtest")}
    `;

    const btBtn = document.getElementById("run-bt-btn");
    if (btBtn) {
      if (IS_STATIC) {
        btBtn.disabled = true;
        btBtn.title = "Re-running walk-forward backtest requires local Python runtime (`sleeper-lockin backtest`)";
      } else {
        btBtn.addEventListener("click", triggerBacktestRun);
      }
    }

    renderTable({
      container: "#bt-tier-table",
      rows: tierRows,
      searchable: false,
      columns: [
        { key: "tier", label: "Tier", type: "player", pinned: true, help: "Player scoring tier bucket" },
        { key: "n", label: "Games", type: "rank", help: "Out-of-sample evaluation games" },
        { key: "season_avg_mae", label: "Avg MAE", type: "num", decimals: 3, grad: "rev", help: "Baseline Season Avg MAE" },
        { key: "model_mae", label: "v6 MAE", type: "num", decimals: 3, grad: "rev", help: "v6 model MAE (lower = more accurate)" },
        { key: "bias", label: "Bias", type: "num", signed: true, decimals: 3, grad: "div", help: "Mean error (pred minus actual)" },
        { key: "coverage_68_pct", label: "68% Cov", type: "pct", decimals: 1, grad: "seq", help: "Empirical coverage of 16%–84% conformal bounds" },
      ],
      legend: [
        ["v6 MAE vs Avg MAE", "Mean Absolute Error improvement over simple season average"],
        ["Bias & 68% Cov", "Signed mean error (near 0 ideal) & conformal interval accuracy (~68% ideal)"],
      ],
      colorKey: "Blue → Emerald = lower MAE & higher 68% Cov; Emerald/Rose = positive vs negative Bias.",
    });

    Charts.plotFeatureImportance("bt-imp-chart", rep.feature_importance, {
      title: "Stage 2 · Context FPTS Drivers (FPTS / 1-SD shift)",
      xTitle: "|Beta| (FPTS per +1 SD)",
      unit: "FPTS",
    });
    if (minImp && minImp.length) {
      Charts.plotFeatureImportance("bt-min-imp-chart", minImp, {
        title: "Stage 1 · Playing Time Drivers (Minutes / 1-SD shift)",
        xTitle: "|Beta| (Minutes per +1 SD)",
        unit: "min",
      });
    } else {
      const mEl = document.getElementById("bt-min-imp-chart");
      if (mEl) mEl.innerHTML = `<div class="muted" style="padding:18px;">Run Backtest to populate Stage-1 Minutes Drivers.</div>`;
    }
  }

  async function triggerBacktestRun() {
    if (!(await _requireSignInForAction("run the backtest"))) return;
    const btn = document.getElementById("run-bt-btn");
    if (btn) { btn.disabled = true; btn.textContent = "⏳ Running Walk-Forward..."; }
    try {
      const rep = await apiPost(`/api/backtest/run?${qs({ league_id: state.leagueId })}`, {}, { timeoutMs: 90000 });
      state.cache.backtest = rep;
      renderBacktest(rep);
      showToast("Walk-forward backtest updated.");
    } catch (err) {
      showErrorBanner(err.message, triggerBacktestRun);
      showToast(err.message, true);
      if (btn) { btn.disabled = false; btn.textContent = "🔄 Re-Run Backtest"; }
    }
  }

  // ------------------------------------------------------------------ EVENT WIRING
  async function boot() {
    _wireSheetDialog("player-inspector-dialog");
    _wireSheetDialog("matchup-analytics-dialog");
    _wireSheetDialog("manager-dossier-dialog");
    _syncStickyTopbarVar();
    const _tbEl = document.querySelector(".topbar");
    if (_tbEl && typeof ResizeObserver === "function") {
      try {
        const _tbRo = new ResizeObserver(() => _syncStickyTopbarVar());
        _tbRo.observe(_tbEl);
      } catch (_) {}
    }
    window.addEventListener("resize", _syncStickyTopbarVar);
    document.body.classList.toggle("tab-gameday", (state.hub || "gameday") === "gameday");
    document.getElementById("error-dismiss-btn").addEventListener("click", clearErrorBanner);
    document.getElementById("error-retry-btn").addEventListener("click", () => {
      if (typeof _lastRetryFn === "function") {
        const fn = _lastRetryFn;
        clearErrorBanner();
        fn();
      }
    });

    document.querySelectorAll(".nav-item[data-hub], .mobile-bottom-item[data-hub]").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.hub));
    });

    document.querySelectorAll(".hub-subbar").forEach((bar) => {
      const subBtns = [...bar.querySelectorAll(".hub-subtab[data-hub][data-sub]")];
      subBtns.forEach((btn, idx) => {
        btn.addEventListener("click", () => {
          const target = btn.dataset.sub;
          switchTab(target);
        });
        btn.addEventListener("keydown", (e) => {
          let next = -1;
          if (e.key === "ArrowRight") next = (idx + 1) % subBtns.length;
          else if (e.key === "ArrowLeft") next = (idx - 1 + subBtns.length) % subBtns.length;
          else if (e.key === "Home") next = 0;
          else if (e.key === "End") next = subBtns.length - 1;
          if (next >= 0) {
            e.preventDefault();
            subBtns[next].focus();
            switchTab(subBtns[next].dataset.sub);
          }
        });
      });
    });

    // Global delegated click handler so charts, cards, tables & pills can open Manager Dossier cleanly
    document.addEventListener("click", (e) => {
      const target = e.target instanceof Element ? e.target.closest("[data-dossier-manager]") : null;
      if (!target) return;
      const mgr = target.dataset.dossierManager;
      if (!mgr) return;
      e.preventDefault();
      e.stopPropagation();
      _openManagerDossierSheet(mgr);
    });

    const labPillBtn = document.getElementById("topbar-lab-btn");
    if (labPillBtn) {
      labPillBtn.addEventListener("click", () => switchTab("backtest"));
    }

    let _openSettingsDialog = () => {};
    const mobileSettingsBtn = document.getElementById("mobile-settings-btn");
    if (mobileSettingsBtn) {
      mobileSettingsBtn.addEventListener("click", () => _openSettingsDialog());
    }

    const mobileMenuBtn = document.getElementById("mobile-menu-btn");
    const railBackdrop = document.getElementById("rail-backdrop");
    if (mobileMenuBtn && railBackdrop) {
      mobileMenuBtn.addEventListener("click", () => {
        document.getElementById("nav-rail").classList.toggle("open");
        railBackdrop.classList.toggle("open");
      });
    }
    if (railBackdrop) {
      railBackdrop.addEventListener("click", () => {
        document.getElementById("nav-rail").classList.remove("open");
        railBackdrop.classList.remove("open");
      });
    }

    async function _syncUserPrefsIfSignedIn() {
      if (IS_STATIC || !window.LockInAuth || !window.LockInAuth.isSignedIn()) return false;
      try {
        const ok = await window.LockInAuth.saveUserPrefs({
          leagueId: state.leagueId || "",
          username: state.user || "",
          sleeperUsername: state.sleeperUsername || "",
          simWorlds: state.simWorlds,
        });
        if (ok) state.hasSavedPrefs = true;
        return ok;
      } catch (err) {
        console.warn("Could not sync preferences:", err);
        return false;
      }
    }

    document.getElementById("user-select").addEventListener("change", (e) => {
      state.user = e.target.value;
      state.tradeGiveA.clear();
      state.tradeGiveB.clear();
      resetSimulationState();
      invalidateLockDependentCaches();
      initBootstrap()
        .then(() => {
          if (state.homeUser && state.user && state.user !== state.homeUser) {
            showToast(`Scouting ${state.user} — use "Back to ${state.homeUser}" anytime.`);
          } else if (state.user) {
            showToast(`Viewing ${state.user}.`);
          }
          return loadTab(state.activeTab, true);
        })
        .catch((err) => {
          showErrorBanner(err.message, () => initBootstrap().then(() => loadTab(state.activeTab, true)));
          showToast(err.message, true);
        });
    });

    async function selectWeek(targetWeek) {
      const clamped = Math.max(1, Math.min(state.maxWeek || 26, Math.round(Number(targetWeek) || state.liveWeek || 1)));
      state.week = (state.liveWeek && clamped === state.liveWeek) ? 0 : clamped;
      state.cache = {};
      resetSimulationState();
      state.guideDayIdx = 0;
      state.compareRosterIds = [];

      const weekSel = document.getElementById("week-select");
      const prevBtn = document.getElementById("week-prev-btn");
      const nextBtn = document.getElementById("week-next-btn");
      if (weekSel) weekSel.disabled = true;
      if (prevBtn) prevBtn.disabled = true;
      if (nextBtn) nextBtn.disabled = true;
      try {
        await initBootstrap();
        await loadTab(state.activeTab, true);
      } catch (err) {
        showErrorBanner(err.message, () => selectWeek(clamped));
        showToast(err.message, true);
      } finally {
        const curW = Number(state.bootstrap?.week || clamped);
        if (weekSel) weekSel.disabled = false;
        if (prevBtn) prevBtn.disabled = curW <= 1;
        if (nextBtn) nextBtn.disabled = curW >= state.maxWeek;
      }
    }

    const weekSelEl = document.getElementById("week-select");
    if (weekSelEl) {
      weekSelEl.addEventListener("change", (e) => selectWeek(e.target.value));
    }
    const weekPrevEl = document.getElementById("week-prev-btn");
    if (weekPrevEl) {
      weekPrevEl.addEventListener("click", () => {
        const curW = Number(state.bootstrap?.week || state.week || state.liveWeek || 1);
        if (curW > 1) selectWeek(curW - 1);
      });
    }
    const weekNextEl = document.getElementById("week-next-btn");
    if (weekNextEl) {
      weekNextEl.addEventListener("click", () => {
        const curW = Number(state.bootstrap?.week || state.week || state.liveWeek || 1);
        if (curW < state.maxWeek) selectWeek(curW + 1);
      });
    }

    async function _lookupSleeperLeagues(handle, btnEl, listEl, statusEl, onSelect) {
      const clean = String(handle || "").trim();
      if (!statusEl || !listEl) return;
      if (!clean) {
        statusEl.textContent = "Enter a Sleeper username first.";
        statusEl.classList.remove("hidden");
        listEl.classList.add("hidden");
        listEl.replaceChildren();
        return;
      }
      const prevTxt = btnEl ? btnEl.textContent : "";
      if (btnEl) {
        btnEl.disabled = true;
        btnEl.textContent = "Searching...";
      }
      statusEl.textContent = `Looking up NBA leagues for ${clean}...`;
      statusEl.classList.remove("hidden");
      listEl.classList.add("hidden");
      listEl.replaceChildren();
      try {
        const payload = await apiGet(`/api/sleeper/leagues?username=${encodeURIComponent(clean)}`, { timeoutMs: 30000 });
        const leagues = Array.isArray(payload.leagues) ? payload.leagues : [];
        if (payload.username) state.sleeperUsername = String(payload.username);
        if (leagues.length === 0) {
          statusEl.textContent = `No NBA leagues found for ${payload.display_name || clean} in season ${payload.season || "current"}.`;
          return;
        }
        statusEl.textContent = `Found ${leagues.length} NBA league${leagues.length === 1 ? "" : "s"} for ${payload.display_name || clean} (${payload.season}):`;
        leagues.forEach((lg) => {
          const optBtn = document.createElement("button");
          optBtn.type = "button";
          optBtn.className = "sleeper-league-opt";
          if (String(lg.league_id) === String(state.leagueId)) optBtn.classList.add("active");
          const lockTag = lg.is_lockin ? `<span class="badge badge-cyan">Lock-In</span>` : "";
          optBtn.innerHTML = `
            <span class="sleeper-league-opt-main">
              <span class="sleeper-league-opt-name">${escapeHtml(lg.name)}</span>
              <span class="sleeper-league-opt-meta mono">${escapeHtml(lg.league_id)} · ${lg.total_rosters || "?"} teams · ${escapeHtml(lg.season)}</span>
            </span>
            ${lockTag}`;
          optBtn.addEventListener("click", () => {
            listEl.querySelectorAll(".sleeper-league-opt").forEach((b) => b.classList.remove("active"));
            optBtn.classList.add("active");
            if (typeof onSelect === "function") onSelect(lg, payload);
          });
          listEl.appendChild(optBtn);
        });
        listEl.classList.remove("hidden");
      } catch (err) {
        statusEl.textContent = err.message || "Could not look up Sleeper leagues.";
      } finally {
        if (btnEl) {
          btnEl.disabled = false;
          btnEl.textContent = prevTxt || "Find";
        }
      }
    }

    const settingsDialog = document.getElementById("settings-dialog");
    const settingsCloseBtn = document.getElementById("settings-close-btn");
    const settingsSleeperInput = document.getElementById("settings-sleeper-user");
    const settingsFindBtn = document.getElementById("settings-find-leagues-btn");
    const settingsLeaguesList = document.getElementById("settings-leagues-list");
    const settingsLeaguesStatus = document.getElementById("settings-leagues-status");
    const simSel = document.getElementById("sim-worlds-select");
    const simEst = document.getElementById("sim-worlds-est");
    let _settingsPickedUser = null;
    function _updateSimWorldsHint(wVal) {
      if (!simEst) return;
      const w = Number(wVal || state.simWorlds || 1500);
      const muSec = (_simEstMs("matchup", w) / 1000).toFixed(0);
      const lmSec = (_simEstMs("league_matchups", w) / 1000).toFixed(0);
      const sePct = (50.0 / Math.sqrt(Math.max(1, w))).toFixed(2);
      simEst.textContent = `Est. Matchup ~${muSec}s · League Matchups ~${lmSec}s · Win% sampling error ±${sePct}%`;
    }
    const openSettingsDialog = () => {
      if (IS_STATIC || !settingsDialog) return;
      if (simSel) {
        simSel.value = String(state.simWorlds);
        _updateSimWorldsHint(state.simWorlds);
      }
      if (settingsSleeperInput && state.sleeperUsername && !settingsSleeperInput.value) {
        settingsSleeperInput.value = state.sleeperUsername;
      }
      if (!settingsDialog.open) {
        if (typeof settingsDialog.showModal === "function") settingsDialog.showModal();
        else settingsDialog.setAttribute("open", "");
      }
    };
    const closeSettingsDialog = (reason = "cancel") => {
      if (!settingsDialog || !settingsDialog.open) return;
      if (typeof settingsDialog.close === "function") settingsDialog.close(reason);
      else settingsDialog.removeAttribute("open");
    };
    _openSettingsDialog = openSettingsDialog;
    if (settingsDialog) {
      settingsDialog.addEventListener("close", () => {
        settingsDialog.returnValue = "";
      });
      if (!("closedBy" in HTMLDialogElement.prototype)) {
        let pressedOutside = false;
        const outside = (e) => {
          const r = settingsDialog.getBoundingClientRect();
          return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
        };
        settingsDialog.addEventListener("pointerdown", (e) => { pressedOutside = outside(e); });
        settingsDialog.addEventListener("pointerup", (e) => {
          if (pressedOutside && outside(e)) closeSettingsDialog("cancel");
        });
      }
    }
    if (settingsCloseBtn) {
      settingsCloseBtn.addEventListener("click", () => closeSettingsDialog("cancel"));
    }
    if (simSel) {
      simSel.value = String(state.simWorlds);
      _updateSimWorldsHint(state.simWorlds);
      if (IS_STATIC) {
        simSel.disabled = true;
        simSel.title = "Static snapshot — run locally (`sleeper-lockin serve`) to change simulation worlds";
      } else {
        simSel.addEventListener("change", () => _updateSimWorldsHint(simSel.value));
      }
    }
    if (settingsFindBtn && settingsSleeperInput) {
      const runSettingsLookup = () => _lookupSleeperLeagues(
        settingsSleeperInput.value,
        settingsFindBtn,
        settingsLeaguesList,
        settingsLeaguesStatus,
        (lg, payload) => {
          const lidInput = document.getElementById("league-id-input");
          if (lidInput) lidInput.value = lg.league_id;
          _settingsPickedUser = String(payload.display_name || payload.username || "").trim() || null;
          state.sleeperUsername = String(payload.username || settingsSleeperInput.value || "").trim();
        }
      );
      settingsFindBtn.addEventListener("click", runSettingsLookup);
      settingsSleeperInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          runSettingsLookup();
        }
      });
    }
    const settingsBtn = document.getElementById("settings-btn");
    if (settingsBtn) {
      settingsBtn.addEventListener("click", () => openSettingsDialog());
    }
    document.getElementById("apply-league-btn").addEventListener("click", () => {
      const lid = document.getElementById("league-id-input").value.trim();
      if (!lid) return;
      const leagueChanged = lid !== state.leagueId;
      const nextWorlds = simSel ? Number(simSel.value || 1500) : state.simWorlds;
      if (ALLOWED_SIM_WORLDS.includes(nextWorlds)) {
        state.simWorlds = nextWorlds;
        state.simConfig = { ...state.simConfig, canonical_slot_sims: nextWorlds };
        try { localStorage.setItem("sleeper_lockin:sim_worlds", String(nextWorlds)); } catch (_) {}
      }
      if (settingsSleeperInput && settingsSleeperInput.value.trim()) {
        state.sleeperUsername = settingsSleeperInput.value.trim();
      }
      state.leagueId = lid;
      if (leagueChanged) {
        state.user = _settingsPickedUser || null;
        if (state.user) state.homeUser = state.user;
      }
      _settingsPickedUser = null;
      state.cache = {};
      resetSimulationState();
      closeSettingsDialog("apply");
      const afterBoot = leagueChanged ? initBootstrap() : Promise.resolve();
      afterBoot
        .then(() => {
          _syncUserPrefsIfSignedIn();
          return loadTab(state.activeTab, true);
        })
        .then(() => showToast(`Settings applied (${state.simWorlds.toLocaleString()} simulation worlds).`))
        .catch((err) => {
          showErrorBanner(err.message, () => initBootstrap().then(() => loadTab(state.activeTab, true)));
          showToast(err.message, true);
        });
    });

    const onbDialog = document.getElementById("onboarding-dialog");
    const onbSleeperInput = document.getElementById("onb-sleeper-user");
    const onbFindBtn = document.getElementById("onb-find-btn");
    const onbLeaguesList = document.getElementById("onb-leagues-list");
    const onbStatus = document.getElementById("onb-status");
    const onbLeagueInput = document.getElementById("onb-league-id");
    const onbUserInput = document.getElementById("onb-username");
    const onbCloseBtn = document.getElementById("onb-close-btn");
    const onbSaveBtn = document.getElementById("onb-save-btn");

    if (onbDialog) {
      onbDialog.addEventListener("close", () => {
        onbDialog.returnValue = "";
      });
      if (!("closedBy" in HTMLDialogElement.prototype)) {
        let pressedOutside = false;
        const outside = (e) => {
          const r = onbDialog.getBoundingClientRect();
          return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
        };
        onbDialog.addEventListener("pointerdown", (e) => { pressedOutside = outside(e); });
        onbDialog.addEventListener("pointerup", (e) => {
          if (pressedOutside && outside(e)) onbDialog.close("cancel");
        });
      }
    }
    if (onbCloseBtn && onbDialog) {
      onbCloseBtn.addEventListener("click", () => onbDialog.close("cancel"));
    }
    function openOnboardingDialog() {
      if (!onbDialog || IS_STATIC) return;
      if (onbSleeperInput) onbSleeperInput.value = state.sleeperUsername || "";
      if (onbLeagueInput) onbLeagueInput.value = state.leagueId || "";
      if (onbUserInput) onbUserInput.value = state.user || "";
      if (onbStatus) {
        onbStatus.textContent = "";
        onbStatus.classList.add("hidden");
      }
      if (onbLeaguesList) {
        onbLeaguesList.replaceChildren();
        onbLeaguesList.classList.add("hidden");
      }
      if (!onbDialog.open && typeof onbDialog.showModal === "function") {
        onbDialog.showModal();
      }
    }
    if (onbFindBtn && onbSleeperInput) {
      const runOnbLookup = () => _lookupSleeperLeagues(
        onbSleeperInput.value,
        onbFindBtn,
        onbLeaguesList,
        onbStatus,
        (lg, payload) => {
          if (onbLeagueInput) onbLeagueInput.value = lg.league_id;
          if (onbUserInput) onbUserInput.value = String(payload.display_name || payload.username || "").trim();
          state.sleeperUsername = String(payload.username || onbSleeperInput.value || "").trim();
        }
      );
      onbFindBtn.addEventListener("click", runOnbLookup);
      onbSleeperInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          runOnbLookup();
        }
      });
    }
    if (onbSaveBtn && onbDialog) {
      onbSaveBtn.addEventListener("click", async () => {
        const lid = onbLeagueInput ? onbLeagueInput.value.trim() : "";
        const handle = onbSleeperInput ? onbSleeperInput.value.trim() : "";
        const mgr = onbUserInput ? onbUserInput.value.trim() : "";
        if (!lid) {
          if (onbStatus) {
            onbStatus.textContent = "Pick a league above or enter a Sleeper League ID.";
            onbStatus.classList.remove("hidden");
          }
          if (onbLeagueInput) onbLeagueInput.focus();
          return;
        }
        onbSaveBtn.disabled = true;
        try {
          state.leagueId = lid;
          state.user = mgr || null;
          if (handle) state.sleeperUsername = handle;
          state.cache = {};
          resetSimulationState();
          onbDialog.close("save");
          await initBootstrap();
          state.homeUser = state.user;
          renderScoutBanner();
          renderDemoBanner();
          await _syncUserPrefsIfSignedIn();
          await loadTab(state.activeTab, true);
          showToast(`Connected ${state.user || "your team"} & saved to your account.`);
        } catch (err) {
          showErrorBanner(err.message, openOnboardingDialog);
          showToast(err.message, true);
        } finally {
          onbSaveBtn.disabled = false;
        }
      });
    }

    function _renderAuthControls() {
      const wrap = document.getElementById("auth-controls");
      const signInBtn = document.getElementById("auth-signin-btn");
      const userBtn = document.getElementById("auth-user-btn");
      const avatarEl = document.getElementById("auth-avatar");
      const userNameEl = document.getElementById("auth-user-name");
      const popNameEl = document.getElementById("auth-pop-name");
      const popEmailEl = document.getElementById("auth-pop-email");
      if (!wrap || !signInBtn || !userBtn) return;

      renderDemoBanner();
      if (!window.LockInAuth || !window.LockInAuth.isEnabled()) {
        wrap.classList.add("hidden");
        return;
      }
      wrap.classList.remove("hidden");
      const u = window.LockInAuth.getUser();
      if (!u) {
        signInBtn.classList.remove("hidden");
        userBtn.classList.add("hidden");
        const pop = document.getElementById("auth-menu-popover");
        if (pop) {
          pop.classList.remove(":popover-open");
          try { if (typeof pop.hidePopover === "function" && pop.matches(":popover-open")) pop.hidePopover(); } catch (_) {}
        }
        return;
      }
      signInBtn.classList.add("hidden");
      userBtn.classList.remove("hidden");
      const shortName = (u.displayName || u.email || "Account").split(/\s+/)[0].slice(0, 16);
      if (userNameEl) userNameEl.textContent = shortName;
      if (popNameEl) popNameEl.textContent = u.displayName || "Signed in";
      if (popEmailEl) popEmailEl.textContent = u.email || "";
      if (avatarEl) {
        avatarEl.textContent = "";
        if (u.photoURL && /^https:\/\//i.test(u.photoURL)) {
          const img = document.createElement("img");
          img.src = u.photoURL;
          img.alt = "";
          img.referrerPolicy = "no-referrer";
          avatarEl.appendChild(img);
        } else {
          avatarEl.textContent = shortName.charAt(0).toUpperCase() || "A";
        }
      }
    }

    async function _applySyncedUserPrefs() {
      if (!window.LockInAuth || !window.LockInAuth.isSignedIn()) {
        state.hasSavedPrefs = false;
        return { loaded: false, changed: false };
      }
      try {
        const prefs = await window.LockInAuth.loadUserPrefs();
        if (!prefs) {
          state.hasSavedPrefs = false;
          return { loaded: false, changed: false };
        }
        state.hasSavedPrefs = true;
        let changed = false;
        if (prefs.leagueId && prefs.leagueId !== state.leagueId) {
          state.leagueId = prefs.leagueId;
          changed = true;
        }
        if (prefs.username) {
          state.homeUser = prefs.username;
          if (prefs.username !== state.user) {
            state.user = prefs.username;
            changed = true;
          }
        }
        if (prefs.sleeperUsername && prefs.sleeperUsername !== state.sleeperUsername) {
          state.sleeperUsername = prefs.sleeperUsername;
        }
        if (ALLOWED_SIM_WORLDS.includes(prefs.simWorlds) && prefs.simWorlds !== state.simWorlds) {
          state.simWorlds = prefs.simWorlds;
          state.simConfig = { ...state.simConfig, canonical_slot_sims: prefs.simWorlds };
          changed = true;
        }
        return { loaded: true, changed };
      } catch (err) {
        console.warn("Failed to load synced preferences:", err);
        return { loaded: false, changed: false };
      }
    }

    const authSignInBtn = document.getElementById("auth-signin-btn");
    const authSignOutBtn = document.getElementById("auth-signout-btn");
    const authSetupLeagueBtn = document.getElementById("auth-setup-league-btn");
    const authUserBtn = document.getElementById("auth-user-btn");
    const authPop = document.getElementById("auth-menu-popover");
    if (authPop && authUserBtn && !Object.hasOwn(HTMLElement.prototype, "popover")) {
      authUserBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        authPop.classList.toggle(":popover-open");
      });
      document.addEventListener("click", (e) => {
        if (!authPop.contains(e.target) && !authUserBtn.contains(e.target)) {
          authPop.classList.remove(":popover-open");
        }
      });
    }
    if (authSetupLeagueBtn) {
      authSetupLeagueBtn.addEventListener("click", () => {
        if (authPop) {
          authPop.classList.remove(":popover-open");
          try { if (typeof authPop.hidePopover === "function" && authPop.matches(":popover-open")) authPop.hidePopover(); } catch (_) {}
        }
        openOnboardingDialog();
      });
    }
    if (authSignInBtn) {
      authSignInBtn.addEventListener("click", async () => {
        await _requireSignInForAction("sync your locks & settings");
      });
    }
    if (authSignOutBtn) {
      authSignOutBtn.addEventListener("click", async () => {
        if (window.LockInAuth) {
          await window.LockInAuth.signOut();
        }
        state.hasSavedPrefs = false;
        state.onboardingPrompted = false;
        if (authPop) {
          authPop.classList.remove(":popover-open");
          try { if (typeof authPop.hidePopover === "function" && authPop.matches(":popover-open")) authPop.hidePopover(); } catch (_) {}
        }
        showToast("Signed out.");
      });
    }

    if (IS_STATIC) {
      try {
        const mRes = await fetch("./data/manifest.json");
        if (mRes.ok) state.staticManifest = await mRes.json();
      } catch (_) {
        // ignore optional manifest failure
      }
      const m = state.staticManifest || {};
      const actionsUrl = m.actions_url || DEFAULT_ACTIONS_URL;
      const bannerEl = document.getElementById("static-mode-banner");
      if (bannerEl) {
        const wkTxt = m.week ? `Week ${m.week}` : "Latest Snapshot";
        const tsTxt = m.generated_at_utc ? `Updated ${m.generated_at_utc}` : "Automated GitHub Pages snapshot";
        bannerEl.innerHTML = `
          <div class="static-banner-left">
            <span class="static-banner-badge">📡 Static Snapshot Mode</span>
            <span><b>${escapeHtml(wkTxt)}</b> · ${escapeHtml(tsTxt)} · All 9 tabs &amp; Trade Machine active · Lock toggles require local server</span>
          </div>
          <div class="static-banner-actions">
            <a class="btn btn-sm btn-ghost" href="./brief.html">📄 1-Page Brief</a>
            <a class="btn btn-sm btn-primary" href="${escapeHtml(actionsUrl)}" target="_blank" rel="noopener">⚡ Trigger Refresh</a>
          </div>`;
        bannerEl.classList.remove("hidden");
      }
      const settingsBtn = document.getElementById("settings-btn");
      if (settingsBtn) {
        settingsBtn.disabled = true;
        settingsBtn.title = "Static snapshot — run locally (`sleeper-lockin serve`) to switch League ID";
      }
      const refreshBtn = document.getElementById("refresh-btn");
      if (refreshBtn) {
        refreshBtn.innerHTML = `<span class="btn-ic">⚡</span><span class="btn-lbl">Trigger Update</span>`;
        refreshBtn.title = "Open GitHub Actions to run a fresh snapshot on your phone";
      }
    }

    document.getElementById("refresh-btn").addEventListener("click", async () => {
      if (IS_STATIC) {
        const actionsUrl = (state.staticManifest && state.staticManifest.actions_url) || DEFAULT_ACTIONS_URL;
        window.open(actionsUrl, "_blank", "noopener");
        return;
      }
      if (!(await _requireSignInForAction("refresh live data"))) return;
      const btn = document.getElementById("refresh-btn");
      btn.disabled = true;
      btn.innerHTML = `<span class="btn-ic">⏳</span><span class="btn-lbl">Syncing...</span>`;
      try {
        await apiPost(`/api/refresh?${qs({ league_id: state.leagueId })}`, {}, { timeoutMs: 180000 });
        state.cache = {};
        resetSimulationState();
        await initBootstrap();
        await loadTab(state.activeTab, true);
        showToast("Live Sleeper & ESPN boxscores refreshed.");
      } catch (err) {
        showErrorBanner(err.message, () => document.getElementById("refresh-btn").click());
        showToast(err.message, true);
      } finally {
        btn.disabled = false;
        btn.innerHTML = `<span id="refresh-spin" class="btn-ic">${CK_REFRESH_SVG}</span><span class="btn-lbl">Refresh Data</span>`;
      }
    });

    let _wasCompactWeek = window.innerWidth <= 600;
    window.addEventListener("resize", () => {
      const isCompact = window.innerWidth <= 600;
      if (isCompact !== _wasCompactWeek) {
        _wasCompactWeek = isCompact;
        if (state.weeksList) syncWeekSelectLabels(state.weeksList, state.bootstrap?.week);
      }
    });

    setSkeleton("gameday");

    let shouldPromptOnboarding = false;
    if (!IS_STATIC && window.LockInAuth) {
      await window.LockInAuth.init();
      _renderAuthControls();
      if (window.LockInAuth.isSignedIn()) {
        const initPrefs = await _applySyncedUserPrefs();
        if (!initPrefs.loaded && !state.onboardingPrompted) {
          shouldPromptOnboarding = true;
        }
      }
      window.LockInAuth.onChange(async (_user, meta) => {
        _renderAuthControls();
        if (!meta || !meta.changed) return;
        let prefRes = { loaded: false, changed: false };
        if (window.LockInAuth.isSignedIn()) {
          prefRes = await _applySyncedUserPrefs();
        } else {
          state.hasSavedPrefs = false;
          state.onboardingPrompted = false;
        }
        invalidateLockDependentCaches();
        resetSimulationState();
        try {
          await initBootstrap();
          await loadTab(state.activeTab, true);
          if (window.LockInAuth.isSignedIn() && !prefRes.loaded && !state.onboardingPrompted) {
            state.onboardingPrompted = true;
            openOnboardingDialog();
          }
        } catch (err) {
          showErrorBanner(err.message, () => loadTab(state.activeTab, true));
        }
      });
    }

    try {
      await initBootstrap();
      await loadGameDay(false);
      if (shouldPromptOnboarding) {
        state.onboardingPrompted = true;
        openOnboardingDialog();
      }
    } catch (err) {
      showErrorBanner(err.message, boot);
      showToast(err.message, true);
      document.getElementById("view-gameday").innerHTML =
        `<div class="glass-card"><div class="kpi-lbl kpi-neg">Startup Error</div><div class="call-why">${escapeHtml(err.message)}</div></div>`;
    }
  }

  window.addEventListener("DOMContentLoaded", boot);
})();
