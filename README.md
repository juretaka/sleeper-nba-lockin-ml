# Sleeper NBA Lock-In ML & Guidance Suite (`v5`)

A complete fantasy basketball prediction, Lock-In optimal stopping, waiver/streaming, trade evaluation, and playoff simulation suite built for **Sleeper NBA Lock-In** leagues—designed to run **both locally on desktop** (full interactive Streamlit dashboard & model lab) and **online on mobile** (automated GitHub Actions + GitHub Pages mobile brief + Streamlit Community Cloud + Gemini-ready daily digest).

---

## Architecture

- **`src/sleeper_lockin/data/`**: Automated ESPN NBA boxscore & schedule ingestion (`espn.py`) with incremental Parquet caching + live Sleeper API client (`sleeper.py`) supporting dynamic league scoring & injury flags.
- **`src/sleeper_lockin/features.py`**: Single source of truth for all 23 `V5_FEATURES` with **100% training/live inference parity** (season averages, Star hinge, 5g/10g EWMAs, rolling volatility, rest/B2B/altitude B2B, causal opponent defense multiplier, pace, live teammate injury vacuum, opponent rim protector out, and NBA Cup interactions).
- **`src/sleeper_lockin/model.py`**: `LockInHybridModel` (`v5`) — Anchor (`0.55*savg + 0.45*ewma10`) + Ridge (`L2=45`) + `HistGradientBoostingRegressor` residual + normalized `q16`/`q84` quantile GBDTs + walk-forward OOF tier-stratified conformal calibration, saved to `artifacts/model_v5.joblib`.
- **`src/sleeper_lockin/engine/`**:
  - `lockin_dp.py`: EV-optimal Gamma backward-induction DP, **Score-Aware Win%-Optimal Lock-In Cutoffs**, bipartite optimal legal lineup solver (`scipy.optimize.linear_sum_assignment`), and smart lock-status detection.
  - `waivers.py`: Free-agent scanner ranked by remaining-week EV, injury-vacuum boost, B2Bs, and **Marginal Matchup Win% Gain**.
  - `trades.py`: Rest-of-season + Playoff Weeks 22–24 valuations and arbitrary `N-for-M` trade evaluator with waiver replacement-level adjustment.
  - `power_rankings.py`: 10,000-season + 6-team playoff bracket Monte Carlo simulator.
  - `backtest.py`: Strictly causal walk-forward backtester comparing Season Avg vs `v5` MAE/RMSE, tier calibration, and Lock-In policy edge (`Passive` vs `Naive +5/+3/+1` vs `v5 DP` vs `Oracle`).
- **`app.py`**: 5-tab interactive Streamlit dashboard.
- **`reports/daily_brief.md` & `docs/index.html`**: Concise Gemini-ready brief and responsive dark-mode mobile HTML report.

---

## Desktop Setup & Usage

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements-dev.txt
pip install -e . --no-deps
```

### CLI Commands
```bash
# 1. Sync 2025-26 & 2026-27 NBA boxscores from ESPN
python -m sleeper_lockin fetch-data

# 2. Train v5 model and save artifacts/model_v5.joblib
python -m sleeper_lockin train

# 3. Run walk-forward out-of-sample backtest
python -m sleeper_lockin backtest

# 4. Run live daily analysis & generate mobile outputs
python -m sleeper_lockin run-daily --league 1411447269626003456 --user jiraka
```

### Launch Full Desktop Dashboard
```bash
streamlit run app.py
```

---

## Free Mobile & Online Setup

1. **Automated Daily Briefs (GitHub Actions)**:
   - `.github/workflows/daily_update.yml` runs twice daily (16:00 & 23:00 UTC) and can also be triggered on demand in one tap from the GitHub mobile app (`Actions -> Daily Lock-In Update -> Run workflow`).
   - Optionally set repository Variables `SLEEPER_LEAGUE_ID` and `SLEEPER_USERNAME` in GitHub Settings.
2. **Mobile Static Report (GitHub Pages)**:
   - In GitHub repo `Settings -> Pages`, set Source to **Deploy from a branch**, branch `main`, folder `/docs`.
   - Bookmark your GitHub Pages URL on your phone for instant dark-mode Lock-In cutoffs, Win%, waivers, and power rankings.
3. **Interactive Mobile Web App (Streamlit Community Cloud — Free)**:
   - Connect `juretaka/sleeper-nba-lockin-ml` on [share.streamlit.io](https://share.streamlit.io/) with main file `app.py`. Because trained weights are saved in `artifacts/model_v5.joblib`, it loads in seconds on mobile and lets you toggle Lock status overrides or run trades anywhere.
4. **Gemini Mobile App Q&A**:
   - Open `reports/daily_brief.md` from GitHub mobile (or tell Gemini Tasks to fetch it / paste it into Gemini) to ask follow-up questions with accurate live projections, DP cutoffs, and Win% numbers already precomputed.
