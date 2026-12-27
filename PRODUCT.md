# PRODUCT.md

> Impeccable product context (`/impeccable init`) for **Sleeper NBA Lock-In Pro Suite**.

## Register
- **Mode:** `Operate` — live tactical decision tool. Speed, legibility, and clear action hierarchy beat marketing flourish or decorative prose.

## Platform
- **Primary:** Mobile web (360px–430px) for quick pre-tip-off check-ins and one-handed Lock/Pass calls.
- **Secondary:** Desktop web (1280px+) for multi-player slot planning, roster comparison, trade machine, waivers, and historical analysis.

## Users
- Sleeper NBA Lock-In fantasy basketball managers (league owner + league-mates signed in with private Google accounts).
- Each user connects their own Sleeper League ID and team; locks, settings, and What-If scenarios are strictly private per Google account.

## Main Task
In under 10 seconds on a phone:
1. Know current matchup **Win%** and **Margin** (with plausible range).
2. Spot which open player scores should be **LOCKED right now** versus quietly held/passed.
3. Compare collision-free **Holistic Plans** or stage **What-If** edits without mutating live locks.
4. Commit staged locks/slots in one tap without scrolling through ~4,800px of stacked cards.

## Hard Constraints
- **Zero dropped analytics:** Preserve `Win% Cut`, `EV Cut`, plausible win range (`win_prob_low`–`win_prob_high`), 40,000 correlated game sims, bipartite 9-slot legality (`PG`, `SG`, `G`, `SF`, `PF`, `F`, `C`, `UTIL`, `UTIL`), live vs What-If modes, private per-account Firestore sync, and all 9 suite tabs.
- **Core engine separation:** Keep ML/DP engines headless (zero web-framework imports).
- **Real data only:** Never invent fake scores, availability, or mock matchup projections in production code.

## Principles
1. **One dominant figure wins:** Win% leads every Game-Day screen; team totals and margin support it inline instead of competing in 4 equal KPI boxes.
2. **Urgent actions shout; holds stay quiet:** Actionable `LOCK` calls get solid saturated fills; `Pass`/hold rows stay calm outlines so the eye lands on decisions immediately.
3. **Ledger density over card soup:** Prefer flat `1px` hairline-divided rows over rounded cards inside cards with gaps and drop shadows.
4. **Unmistakable mode signaling:** A full-bleed color-blocked scoreboard band shifts color between `Live` and `What-If` sandbox mode so users never wonder if edits save to disk.
5. **Progressive disclosure on mobile:** Split Game-Day into focused sub-tabs (`Decisions`, `Rosters`, `Charts`, `Court`) and tap-to-expand player drawers; move secondary tools under `More`.
