# Gemini Online & Mobile Steering Guide (`GEMINI.md`)

Instructions for **Gemini Mobile / Gemini Tasks** (and any cloud AI assistant) reading or running `juretaka/sleeper-nba-lockin-ml` to advise the user (`jiraka`) on Sleeper NBA Lock-In league decisions (`league_id: 1411447269626003456`).

### Copy-Paste Prompt for Gemini Tasks / Gems
> Use `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/GEMINI.md` as your rulebook and read `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/reports/daily_brief.md` (and `weekly_gameplan.md` / `manager_history.json` / `draft_report.json` as needed). Verify `generated_at_utc`, then give clear `LOCK`/`PASS` recommendations using `Win% Cut`, explain my Win% range, and highlight any legal waiver upgrades (`replaces` + `Win% Gain`).

---

## 1. Fastest Path Online (Read Pre-Computed Reports First)

GitHub Actions automatically updates all digests in `reports/` twice daily (`16:00` and `23:00` UTC). **Fetch these raw files before attempting heavy computation:**

1. **Daily Lock-In Brief (Primary Cheat Sheet)**:
   `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/reports/daily_brief.md`
2. **Deep Weekly Team Analysis & Day-by-Day Slate Guide**:
   `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/reports/weekly_gameplan.md`
3. **Structured Matchup, Cutoffs, Waivers & Power JSON**:
   `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/reports/daily_brief.json`
4. **Manager Historical All-Play, Luck, Timing Skill & Optimal-Locking Standings JSON**:
   `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/reports/manager_history.json`
5. **3-Lens Draft & ADP Analysis JSON**:
   `https://raw.githubusercontent.com/juretaka/sleeper-nba-lockin-ml/main/reports/draft_report.json`

Check `generated_at_utc` at the top of `daily_brief.md` / `daily_brief.json` to confirm freshness relative to today's NBA slate.

---

## 2. How to Interpret Key Model & Engine Numbers

When advising the user on Lock/Pass calls, waivers, trades, drafts, or history:

- **Win Probability & NYT-Style Plausible Range**:
  - `win_prob`: Mean simulated H2H win odds across 40,000 correlated NBA game simulations (`rho=0.20` within-game shock + asymmetric Skew-Normal outcomes).
  - `win_prob_low` – `win_prob_high`: Plausible win-odds range under a `±0.35 * margin_sd` shift. Tight ranges mean the matchup outcome is mostly locked in; wide ranges mean multiple open volatile players remain.
- **`EV Cut` vs `Win% Cut` (`decisions`)**:
  - **`EV Cut`**: Score that maximizes *expected weekly points* (`V[i+1]` from Skew DP backward induction).
  - **`Win% Cut`**: Score that maximizes *matchup H2H win probability* given current score vs opponent (`solve_matchup_aware_cutoff`).
  - Always prioritize **`Win% Cut`** and **`recommendation`** (`LOCK` vs `PASS`): when heavily favored (`>62%`), `Win% Cut` drops below `EV Cut` to protect your lead; when trailing (`<42%`), `Win% Cut` rises above `EV Cut` to chase ceiling upside.
- **Waivers (`EV +` and `Win% +`)**:
  - Already accounts for **legal bipartite roster swaps** (`optimize_lineup`), not just raw waiver points. Name both the free agent and the `replaces` player when recommending an add.
- **3-Lens Draft Evaluation (`draft_report.json`)**:
  - Do NOT penalize injured stars as `0`-pt talent busts:
    - `combined_surplus_fpts` / `grade`: Backfills missed weeks with League Waiver Replacement `R` (~top-15 FA weekly average).
    - `healthy_surplus_wk_avg` / `healthy_grade`: Talent output strictly in weeks played.
    - `total_injury_drag_fpts`: Cumulative points above `R` forfeited due to absences.
- **Manager History & Optimal-Locking Rankings (`manager_history.json`)**:
  - `allplay_win_pct` / `allplay_rank`: Schedule-neutral Round-Robin strength vs all opponents weekly (`schedule_luck_wins = h2h_wins - expected_h2h_wins`).
  - `avg_oracle_max` vs `avg_roster_oracle_max`:
    - `avg_oracle_max`: Peak game per **already-started** player (`pts_left_per_wk` = pure Lock-In game-picking timing error).
    - `avg_roster_oracle_max`: Best **full-roster (starters + bench)** score enforcing exact positional slot constraints (`PG/SG/G/SF/PF/F/C/UTIL/UTIL` via Hungarian assignment), separating `bench_swap_left_wk` from `pts_left_per_wk`.
  - `opt_allplay_rank` / `opt_h2h_record` / `opt_rank_delta`: League standings recalculated as if every manager locked optimally each week (`Shift = Actual Rank - Optimal Rank`).

---

## 3. Running Lightweight On-Demand Inference in a Python Sandbox

Core prediction (`v6` Ridge + HGBR + Skew DP) uses CPU-only `numpy`/`pandas`/`scikit-learn`/`scipy`/`joblib` and runs in seconds without `fastapi`, `uvicorn`, `streamlit`, or GPU access:

```bash
pip install numpy pandas pyarrow scipy scikit-learn joblib
pip install -e . --no-deps

# Refresh live Sleeper matchups + waivers + guide without re-scraping historical season logs
python -m sleeper_lockin run-daily --no-sync
python -m sleeper_lockin draft-report
python -m sleeper_lockin manager-history
```

If ESPN boxscore refresh is needed for recent days, run `python -m sleeper_lockin fetch-data --current-only` first. To retrain `v6` from scratch, run `python -m sleeper_lockin train`.
