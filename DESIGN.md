# DESIGN.md

> Impeccable visual system record (`/impeccable document`) replacing the legacy dark-glass card stack for **Sleeper NBA Lock-In Pro Suite**.

## Slop Audit: Patterns Eliminated
Items flagged by the Impeccable anti-pattern catalog (`https://impeccable.style/slop/`) and explicitly banned in the redesign:
- **Side-tab accent borders (`inset 3px 0 0` / vertical stripes):** Replaced with solid 3-letter NBA team monogram tiles (`DEN`, `OKC`, `MIN`, `HOU`, `CLE`, `BOS`, `CHI`) with WCAG AA+ foreground ink.
- **Card-in-card nesting:** Eliminated outer card wrappers containing inner KPI/player/plan cards. Layout uses one full-bleed scoreboard band + flat `1px` hairline-divided ledger rows.
- **Equal 4-box KPI grid (`status-chip soup`):** Replaced with one dominant condensed `Win%` figure flanked by compact inline `My vs Opp` scores and margin.
- **Ambient radial-gradient halos & glassmorphism:** Removed `radial-gradient` background glows and `backdrop-filter: blur(...)` chrome.
- **Single-font monotony (`Inter` everywhere):** Replaced with a 3-role pairing (athletic condensed display numerals + geometric sans UI + tabular monospace telemetry).
- **Reflexive AI cream/beige & purple-on-dark:** Zero purple/violet accents on dark surfaces and zero murky beige defaults.
- **Hairline border + wide drop shadow (`ghost cards`):** Flat structural hairlines for rows; elevation reserved strictly for overlays/sheets/floating commit bar.
- **Gray text on colored backgrounds:** Every colored band, pill, and monogram uses hue-matched high-contrast foreground ink (`>= 4.5:1`).
- **Pulsing status dots, gradient headline text, AI kickers, and `<12px` micro-text:** Removed completely.

## Typography
- **Display Numerals:** `Barlow Condensed` (700/800) in production (local condensed sans fallback in sandboxed previews). Reserved strictly for scoreboard `Win%`, team totals, and margin.
- **UI Sans:** `DM Sans` (500/700) for player names, tabs, buttons, and concise labels.
- **Tabular Telemetry:** `JetBrains Mono` (500/700, `font-variant-numeric: tabular-nums`) for `FPTS`, `Win% Cut`, `EV Cut`, and deltas.
- **Fixed `Operate` Scale:**
  - Scoreboard Hero (`Win%`): `28px` / `1.0` / `800`
  - Team Score: `18px` / `1.1` / `700`
  - Section / Sheet Title: `15px` / `1.25` / `700`
  - Ledger Player Name & FPTS: `14px` / `1.3` / `700`
  - Meta / Label / Button Floor: `12px` / `1.35` / `600` (hard minimum — zero `10px`/`11px` UI text)

## Visual Directions (OKLCH)
Three interchangeable, zero-slop palettes. Each supports **full-bleed mode shifting** (Live band vs Sapphire/Cobalt What-If band):

### 1. Box Score Signal (Crisp Daylight)
- Canvas: `oklch(99% 0.004 240)` (`#fcfdff`)
- Surface / Sub-band: `oklch(96.5% 0.006 240)` (`#f1f5f9`)
- Hairline Divider: `oklch(88% 0.012 240)` (`#d8e0ea`)
- Ink / Muted: `oklch(18% 0.015 245)` / `oklch(44% 0.018 245)`
- Live Scoreboard Band: Deep Forest Emerald `oklch(34% 0.09 162)` (`#0e4f3c`), `#ffffff` ink
- What-If Scoreboard Band: Signal Sapphire `oklch(44% 0.16 255)` (`#164ea8`), `#ffffff` ink
- Action LOCK (Solid): Emerald `oklch(48% 0.15 155)` (`#0f7a55`), `#ffffff` ink
- Action Pass (Quiet Outline): Hairline border with Warm Ochre ink `oklch(48% 0.14 58)` (`#9a5b08`)

### 2. Hardwood Press (Editorial Paper)
- Canvas: `oklch(97.5% 0.006 95)` (`#faf9f6`)
- Surface / Sub-band: `oklch(94.5% 0.008 95)` (`#efede7`)
- Hairline Divider: `oklch(86% 0.012 90)` (`#dad6cd`)
- Ink / Muted: `oklch(16% 0.01 260)` / `oklch(42% 0.012 260)`
- Live Scoreboard Band: Vermilion Court Orange `oklch(52% 0.19 32)` (`#c84118`), `#ffffff` ink
- What-If Scoreboard Band: Royal Cobalt `oklch(46% 0.17 258)` (`#1e4fae`), `#ffffff` ink
- Action LOCK (Solid): Kelly Green `oklch(49% 0.15 152)` (`#12794d`), `#ffffff` ink
- Action Pass (Quiet Outline): Hairline border with Ink-Amber `oklch(46% 0.14 50)` (`#934b09`)

### 3. Tunnel Nightcast (High-Contrast Dark, Zero Neon Glow)
- Canvas: `oklch(15% 0.014 245)` (`#0d141c`)
- Surface / Sub-band: `oklch(20% 0.016 245)` (`#15202c`)
- Hairline Divider: `oklch(30% 0.018 245)` (`#283748`)
- Ink / Muted: `oklch(96% 0.006 240)` / `oklch(72% 0.016 240)`
- Live Scoreboard Band: Deep Sapphire-Teal `oklch(28% 0.08 228)` (`#0c3b54`), `#f8fafc` ink
- What-If Scoreboard Band: Signal Cobalt `oklch(37% 0.14 256)` (`#1c4899`), `#f8fafc` ink
- Action LOCK (Solid): Vivid Emerald `oklch(72% 0.17 156)` (`#31cf8e`), `#041b11` ink
- Action Pass (Quiet Outline): Hairline border with Signal Tangerine `oklch(76% 0.15 58)` (`#f4ad59`)

## Shape & Density
- **Radii:** `0px` for full-bleed bands and ledger rows, `4px` for team monogram tiles, `6px` for buttons/chips, `12px` for bottom sheet and floating commit dock.
- **Game-Day Anti-Scroll Structure:**
  1. Full-bleed color-blocked **Scoreboard Band** (Week stepper, `Live | What-If`, dominant `Win%`, `My vs Opp`, momentum bar).
  2. Flat **4-tab Game-Day Deck** (`Decisions`, `Rosters`, `Charts`, `Court`) with `2px` underline active indicator.
  3. Single-row scrollable **Holistic Plan** selector strip + compact filter counts.
  4. Flat `1px` hairline-divided **Ledger Rows** (~52px height on mobile) — tap any row to reveal game log, `Win% Cut` vs `EV Cut`, and Slot Pin chips.
  5. Floating **Commit Dock** when staged changes exist.
  6. Flat **5-tab Mobile Bottom Nav** (`Game-Day`, `Matchups`, `Waivers`, `Trade`, `More`) opening a clean sheet for secondary tools (`Guide`, `Rankings`, `History`, `Draft`, `Model Lab`, `League`).

## Motion
- Crisp, functional transitions only (`120–160ms ease-out` for mode band shift, row expand, and button state). Zero pulsing dots, marquees, or spring overshoot.
