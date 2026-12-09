# Sleeper NBA Lock-In ML (`v4`)

NBA Cup-aware **Anchor-Residual Hybrid (`Ridge + GBDT`)** prediction model, heteroscedastic tier-conformal uncertainty intervals, and Gamma backward-induction Dynamic Programming (DP) Lock-In optimizer with 60,000-trial Monte Carlo matchup simulation.

## What's Included
- `src/backtest_2025_26_v3.py` — Causal feature engineering (`FEATURE_NAMES`), `FastGBDT`, tier-conformal calibration, and out-of-sample 2025–26 Lock-In policy backtester.
- `src/predict_week6_v4_cup.py` — `v4` Anchor-Residual Hybrid adding `is_nba_cup` and `cup_x_star` features trained on 26,648 NBA games.
- `src/predict_week8_v4_cup.py` — Live Sleeper API + ESPN NBA API runner (pulls 2026–27 player stats, live team defense/pace multipliers, and Week 8 schedule including NBA Cup Championship) to output per-game DP lock cutoffs and 60,000-trial matchup win odds.

## Setup
```bash
pip install -r requirements.txt
python3 src/predict_week8_v4_cup.py
```
