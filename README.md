# Sleeper NBA Lock-In ML & Guidance Suite (`v6`)

A complete fantasy basketball prediction, Lock-In optimal stopping, waiver/streaming, trade evaluation, draft diagnostics, manager history, and playoff simulation suite built for **Sleeper NBA Lock-In** leagues—designed to run **both locally on desktop** (modern FastAPI + HTML/JS Pro dashboard, Streamlit dashboard, and full CLI) and **online on mobile** (automated GitHub Actions + GitHub Pages mobile report + Gemini Tasks/Mobile pre-computed digests).

---

## Quick Start (Everyday Use)

- **Windows 1-Click Launch:** Double-click [`start_dashboard.bat`](start_dashboard.bat) in the project folder to launch `http://127.0.0.1:8050` in your default browser (press `Ctrl+C` in the terminal window to stop the server).
- **PowerShell Launch (already installed):**
  ```powershell
  .venv\Scripts\sleeper-lockin.exe serve
  ```
- **Different Port (if `8050` is busy):**
  ```powershell
  .venv\Scripts\sleeper-lockin.exe serve --port 8051
  ```
- **Switch Team / Week / League Live:** Use the **Team**, **Week** (`0` = current live Sleeper week), or **⚙️ League** button right in the top bar, or click **🔄 Refresh Data** to sync the latest ESPN boxscores & Vegas lines.

---

## Architecture & File Map

- **`src/sleeper_lockin/data/`**:
  - `espn.py`: NBA boxscore, starter status, ESPN Vegas Over/Under & spread odds (`home_vegas_total`, `home_vegas_spread`), and future schedule ingestion into Parquet (`data/game_logs_2025_26.parquet`, `data/game_logs_2026_27.parquet`).
  - `sleeper.py`: Live Sleeper league snapshot client (dynamic scoring rules, matchup pairings, Lock-In states, draft picks, ADP, and multi-season historical weekly matchups).
- **`src/sleeper_lockin/features.py`**:
  - Strictly causal `V6_FEATURES` engineering with **100% training/live inference parity**: minutes role & trend, rest/B2B/altitude B2B, Vegas game total & implied team score, Defense-vs-Position (`DvP`), pace, teammate injury vacuum, rim-protector absences, and NBA Cup effects.
- **`src/sleeper_lockin/model.py`**:
  - `LockInHybridModel` (`v6`): Two-Stage **Minutes × Efficiency** predictor (Stage 1 minutes Ridge + HGBR, Stage 2 fantasy efficiency per minute Ridge + HGBR Residual + Anchor) with asymmetric conformal `q16`/`q84` quantile GBDTs calibrated chronologically out-of-sample, saved to `artifacts/model_v6.joblib`.
- **`src/sleeper_lockin/engine/`**:
  - `lockin_dp.py`: Skew-matched 40,000-trial Monte Carlo simulator (`rho=0.20` same-game correlation), backward-induction EV Lock-In DP, **Matchup Win%-Optimal Lock Cutoffs**, and Hungarian bipartite optimal lineup solver (`optimize_lineup`).
  - `team_guide.py`: Weekly team posture evaluator, positional strength vs league average, day-by-day NBA slate walkthrough, and markdown gameplan exporter (`reports/weekly_gameplan.md`).
  - `waivers.py`: Active free-agent scanner evaluating legal positional swaps + matchup `Win%` delta + next-week DP carryover.
  - `trades.py`: Rest-of-season + Playoff Weeks 22–24 valuations with adjustable injured-player availability and replacement-level `N-for-M` trade evaluation.
  - `power_rankings.py`: 10,000-season + 6-team playoff bracket Monte Carlo simulator (injury-adjusted vs healthy ceiling).
  - `manager_history.py`: Multi-season Round-Robin All-Play rankings, Schedule Luck, 9-slot normalization, **Starter Timing Oracle** vs **Full-Roster Slot-Constrained Oracle (including bench + positional slot rules)**, Passive Auto-Lock baseline, Lock-In Skill Grade, and **Standings If Everyone Locked Optimally**.
  - `draft_analyzer.py`: **3-Lens Draft & ADP Evaluator** (`Combined WAR`, `Healthy Talent Only`, `Raw Total`), Isotonic Pick Curve regression, Injury Drag attribution, `Round.Pick` notation, and Undrafted Breakouts (`reports/draft_report.json`).
  - `backtest.py`: Chronological walk-forward out-of-sample audit (`artifacts/backtest_report.json`).
- **`src/sleeper_lockin/web/`**:
  - `server.py`: FastAPI REST API + TTL caching + JSON sanitization + static server.
  - `static/` (`index.html`, `styles.css`, `tables.js`, `charts.js`, `app.js`): Bespoke **Sleeper / Sports Analytics Pro** dark-mode SPA with NYTimes-style win-odds gradient needle gauge & plausible range, smart canvas-measured auto-sizing sortable tables, RGBA dark-mode gradients, hover tooltips, legend drawers, robust retry/rollback error handling, and per-tab **Methodology & Formulas** drawers.
- **`app.py` + `src/sleeper_lockin/ui_helpers.py`**: Interactive 8-tab Streamlit fallback dashboard with pure-Python table gradients (`ui_helpers.py`).
- **`src/sleeper_lockin/brief.py`**: Generates lightweight **Gemini-ready** `reports/daily_brief.md`, `reports/daily_brief.json`, and mobile static HTML `docs/index.html`.
- **Agent Steering**: `AGENTS.md` (engineering invariants & test commands) and `GEMINI.md` (Gemini online/mobile consumption & interpretation guide).

---

## Desktop Setup & Dashboards

```powershell
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements-dev.txt
pip install -e . --no-deps
```

### Launch the Primary Pro Web Dashboard (Recommended)
```powershell
sleeper-lockin serve
# Starts http://127.0.0.1:8050 and opens your browser automatically
```
Includes all 8 views:
1. **🎯 Game-Day Center**: NYTimes-style Win Odds gradient needle gauge + uncertainty cone & range, Lock/Pass call cards, Interactive Lock-In Matrix (`Lock?` simulation with zero-flicker in-place updates & rollback safety), 40k Score Distribution, Optimal 9-Man Lineup breakdown.
2. **📖 Weekly Guide & Slate**: Posture banner, `.md` export, Positional Strength chart, Day-by-Day slate tabs, Player Deep Dive, Opponent Ceiling Threats.
3. **🌊 Waivers & Streaming**: Position filters, Remaining EV bars, Matchup Win% gain, Next-Week DP carryover, legal swap targets.
4. **🔁 Trade Machine & ROS**: Clickable roster chips, live injured-player availability sliders, Injury-Adjusted vs Healthy Talent toggle, ROS board.
5. **🏆 Power Rankings**: 10,000-season championship, Top-2 Bye, and 6-team Playoff odds.
6. **📈 Manager History**: **Standings If Everyone Locked Optimally** (Full-Roster+Slots vs Starters-Only), Holistic Leaderboard (35 stats), Schedule Luck, Trajectories (Actual vs Starter Max vs Full-Roster Legal Max vs Passive), and Round-Robin H2H Heatmap (Actual vs Optimal Locking).
7. **📋 Draft & ADP Analyzer**: 3-Lens evaluation, Injury vs Talent Quadrant, Isotonic Pick Curve, Report Cards, `Rd.Pk` Pick Explorer, Undrafted Gems, Round Value.
8. **🧪 Model Lab (`v6`)**: Walk-forward MAE/coverage audit, Tier Calibration, Feature Importance.

*(Optional Legacy UI: `streamlit run app.py` launches the Streamlit multi-tab app.)*

---

## CLI Command Reference

```powershell
# 1. Sync NBA boxscores & ESPN Vegas odds
sleeper-lockin fetch-data

# 2. Train Two-Stage v6 production model -> artifacts/model_v6.joblib
sleeper-lockin train

# 3. Run walk-forward out-of-sample backtest -> artifacts/backtest_report.json
sleeper-lockin backtest

# 4. Run live matchup, waivers, rankings, draft & weekly guide -> reports/ & docs/
sleeper-lockin run-daily --league 1411447269626003456 --user jiraka --no-sync

# 5. Generate standalone reports
sleeper-lockin weekly-guide
sleeper-lockin draft-report
sleeper-lockin manager-history --season current

# 6. Launch local Pro Web UI
sleeper-lockin serve --port 8050
```

---

## Configuration (`config.json` & Environment Variables)

Defaults target league `1411447269626003456` and manager `jiraka`. You can override them in any of three ways (highest priority first):
1. **Dashboard Header UI** (**Team**, **Week**, **⚙️ League** controls).
2. **Environment Variables** (also used by GitHub Actions):
   - `SLEEPER_LEAGUE_ID` — Sleeper league ID
   - `SLEEPER_USERNAME` — Default manager display name
   - `SLEEPER_SEASON` — Season string (e.g. `"2026"`)
3. **Optional `config.json`** in the repository root:
   ```json
   {
     "league_id": "1411447269626003456",
     "username": "jiraka",
     "season": "2026",
     "n_sims": 40000,
     "season_sims": 10000,
     "seed": 2026
   }
   ```

---

## Gemini Online & Mobile Workflow (Zero Desktop Required)

Because `v6` training weights (`artifacts/model_v6.joblib`, ~174 KB) and synced Parquet logs (`data/`, ~530 KB) live in the repository, **Gemini Mobile / Gemini Tasks** and **GitHub Actions** run completely online with zero GPU needed:

1. **Automated Daily Refresh (`.github/workflows/daily_update.yml`)**:
   - Runs daily at **16:00 UTC** and **23:00 UTC** (or on demand in one tap from the GitHub Mobile app: **Actions → Daily Lock-In Update → Run workflow**).
   - Refreshes `reports/daily_brief.md`, `reports/daily_brief.json`, `reports/weekly_gameplan.md`, `reports/draft_report.json`, `reports/manager_history.json`, and `docs/index.html`, then commits them back to `main`.
2. **Weekly `v6` Retrain (`.github/workflows/weekly_retrain.yml`)**:
   - Runs every Monday at **12:00 UTC** to sync fresh boxscores/Vegas lines, retrain `v6`, and update `artifacts/backtest_report.json`.
3. **Enable GitHub Pages (Static Mobile Web View)**:
   - On GitHub, go to **Settings → Pages → Build and deployment → Deploy from a branch**, select branch **`main`** and folder **`/docs`**. Bookmark the published URL on your phone.
4. **Raw URLs for Gemini Mobile / Gemini Tasks**:
   - Daily Lock-In Digest (Markdown): `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/reports/daily_brief.md`
   - Weekly Gameplan & Slate Guide: `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/reports/weekly_gameplan.md`
   - Structured JSON Snapshot (Matchup + Waivers + Power + Draft): `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/reports/daily_brief.json`
   - Manager History & Optimal-Locking JSON: `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/reports/manager_history.json`
   - Draft & 3-Lens ADP Report JSON: `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/reports/draft_report.json`
   - Steering Context for Gemini: `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/GEMINI.md`
5. **Ready-to-Paste Gemini Mobile / Gemini Tasks Prompt**:
   > Read `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/GEMINI.md` and `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/reports/daily_brief.md` (plus `weekly_gameplan.md` if needed). Check `generated_at_utc` first, then tell me my exact LOCK/PASS calls based on `Win% Cut`, my Win% range, and top legal waiver swaps.

---

## Troubleshooting & Testing

- **"Cannot reach local server" or Simulate Lock won't update:** Your local server terminal was closed. Launch `start_dashboard.bat` (or `.venv\Scripts\sleeper-lockin.exe serve`), wait ~2 seconds, then click **Retry**.
- **UI looks stale after pulling an update:** Hard-refresh the browser tab with `Ctrl+Shift+R`.
- **Windows `python` opens Microsoft Store or script activation fails:** Always invoke `.venv\Scripts\python.exe`, `.venv\Scripts\pytest.exe`, or `.venv\Scripts\sleeper-lockin.exe` directly instead of bare `python`.

```powershell
# Run full unit & FastAPI integration suite
.venv\Scripts\pytest.exe -v
```
