# AI Coding Agent Steering (`AGENTS.md`)

Guidance for coding agents (Antigravity, Claude Code, Codex, Cursor, Gemini CLI, GitHub Copilot) working in `juretaka/sleeper-nba-lockin-ml`.

---

## 1. Repository Map & Architectural Separation

- **Core ML & Engines (Headless / Zero-Web-Framework Zone)**:
  - `src/sleeper_lockin/config.py`, `utils.py`, `features.py`, `model.py`, `brief.py`, `cli.py`
  - `src/sleeper_lockin/data/` (`espn.py`, `sleeper.py`)
  - `src/sleeper_lockin/engine/` (`lockin_dp.py`, `team_guide.py`, `waivers.py`, `trades.py`, `power_rankings.py`, `manager_history.py`, `draft_analyzer.py`, `backtest.py`)
  - **CRITICAL INVARIANT**: Keep ALL core modules above **100% free of top-level imports** of `fastapi`, `uvicorn`, `starlette`, or `streamlit`. Gemini online / GitHub Actions headless environments and minimal Python sandboxes must be able to import and execute every CLI/model/engine module without web UI dependencies (enforced by `test_core_imports_without_web_frameworks`).
- **Primary Desktop UI (`src/sleeper_lockin/web/`)**:
  - `server.py`: FastAPI REST server (`create_app()`, `app`), TTL cache (`_cached`), strict JSON sanitizer (`_sanitize`), `/api/*` routes.
  - `static/`: Vanilla HTML/CSS/JS SPA (`index.html`, `styles.css`, `tables.js`, `charts.js`, `app.js`) using Plotly CDN + custom SVG.
- **Secondary Streamlit UI**:
  - `app.py` + `src/sleeper_lockin/ui_helpers.py` (uses `pandas.Styler` without `matplotlib`). Keep working whenever engines change.

---

## 2. Hard Mathematical & Engineering Invariants

1. **Zero Future Data Leakage & Train/Live Feature Parity (`features.py`)**:
   - All rolling averages, EWMAs, standard deviations, team defensive/pace stats (`opp_def_fpts_factor`), and teammate injury vacuums MUST use `.shift(1)` or strictly earlier `game_date` windows in training (`build_training_features`) and identical definitions in live inference (`build_live_player_features`).
   - Any feature added to `V6_FEATURES` must exist in both paths and be verified by `test_causal_features_no_future_leakage` and `test_live_v6_features_injury_return_and_vegas`.
2. **Dynamic League Scoring (`utils.py`, `sleeper.py`)**:
   - Always compute fantasy points using `calc_fpts_vec(..., scoring=snapshot.scoring_settings)` — never hardcode default Sleeper weights when league scoring is available (`pts`, `reb`, `ast`, `stl`, `blk`, `tpm`, `to`, `dd`, `td`, `pts_40p`, `pts_50p`, etc.).
3. **Bipartite Legal Lineup Constraints (`engine/lockin_dp.py`)**:
   - Whenever simulating optimal weekly scores (`analyze_matchup`, `rank_waiver_targets`, `analyze_manager_history`), enforce league starter slot eligibility (`PG`, `SG`, `G`, `SF`, `PF`, `F`, `C`, `UTIL`, `UTIL`) via `optimize_lineup(...)` (`scipy.optimize.linear_sum_assignment`). Do NOT treat bench high scores as unconditionally usable without passing slot constraints.
4. **Manager History Oracle Definitions (`engine/manager_history.py`)**:
   - Keep **Starter-Only Timing Oracle** (`oracle_max_pts` — best NBA game among started players, yielding `pts_left_per_wk`) distinct from **Full-Roster Slot-Constrained Oracle** (`roster_oracle_max_pts` — all starters + bench via `optimize_lineup`, yielding `bench_swap_left_wk`).
5. **FastAPI Serialization & Caching (`web/server.py`)**:
   - Always pass endpoint return payloads through `_sanitize(...)` so `numpy` scalars, `pandas.Timestamp`, and `NaN`/`Inf` never break JSON serialization (`NaN`/`Inf` -> `None`).
   - Note that `TeamState` uses `.fpts` (not `.points_for`).
6. **Frontend Plotly & SmartTable Rules (`web/static/`)**:
   - **`charts.js`**: NEVER spread a shared mutable axis object into `Plotly.newPlot(...)` because Plotly mutates `layout.xaxis` / `layout.yaxis` in place (e.g., setting `type: "category"`). Always use `makeLayout(overrides)` with fresh axis sub-objects and `automargin: true`.
   - **`tables.js`**: Preserve raw numeric values on row objects so client-side sorting remains numeric (`null`/`NaN` always sort last); format only at cell render/measurement time.
   - **`app.js`**: Wrap interactive API calls (especially `loadGameDay` lock simulations) in `try / catch / finally` with `state.simBusy` guards, previous-state rollback on failure, `#global-error-banner` Retry recovery, and preserved `<details>` state so the UI never hangs on `"⏳ Updating..."`. Every new tab must include a collapsed `<details class="method-drawer">` entry in `METHODOLOGIES`.

---

## 3. Local Windows Dev & Verification Commands

This machine runs Windows PowerShell 5.1 (use `;` instead of `&&`) with `.venv` Python 3.12:

```powershell
# Run full unit & API test suite (do NOT invoke bare `python` — use .venv)
.venv\Scripts\pytest.exe -v

# Launch Pro Web Dashboard (http://127.0.0.1:8050)
.venv\Scripts\sleeper-lockin.exe serve --port 8050

# Regenerate static Gemini / GitHub Pages reports without waiting on full ESPN scrape
.venv\Scripts\python.exe -m sleeper_lockin run-daily --no-sync
.venv\Scripts\python.exe -m sleeper_lockin draft-report
.venv\Scripts\python.exe -m sleeper_lockin manager-history

# Verify Streamlit app still renders cleanly
.venv\Scripts\python.exe -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('app.py', default_timeout=90).run(); assert not at.exception"
```

Note on Git: `git` on Windows may be installed via MinGit (`$env:LocalAppData\Microsoft\WinGet\Packages\Git.MinGit*\cmd\`). Prepend it to `$env:PATH` if `git` is not on the default shell PATH.
