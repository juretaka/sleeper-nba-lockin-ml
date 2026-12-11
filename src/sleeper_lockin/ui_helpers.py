"""UI helpers for dark-mode table color gradients, header tooltips, and legends."""
from __future__ import annotations

import html
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


_BADGE_COLORS: dict[str, tuple[str, str]] = {
    # Positive / strong
    "LOCK NOW": ("rgba(16, 185, 129, 0.30)", "#6EE7B7"),
    "MUST START": ("rgba(16, 185, 129, 0.28)", "#6EE7B7"),
    "SMASH": ("rgba(16, 185, 129, 0.30)", "#6EE7B7"),
    "ELITE": ("rgba(16, 185, 129, 0.28)", "#6EE7B7"),
    "LOCK IN": ("rgba(16, 185, 129, 0.28)", "#6EE7B7"),
    "A+": ("rgba(16, 185, 129, 0.32)", "#6EE7B7"),
    "A": ("rgba(16, 185, 129, 0.25)", "#6EE7B7"),
    "A-": ("rgba(56, 189, 248, 0.24)", "#7DD3FC"),
    "B+": ("rgba(56, 189, 248, 0.22)", "#7DD3FC"),
    "B": ("rgba(56, 189, 248, 0.16)", "#BAE6FD"),
    # Neutral / wait / conditional
    "HOLD": ("rgba(245, 158, 11, 0.22)", "#FDE68A"),
    "WAIT": ("rgba(245, 158, 11, 0.22)", "#FDE68A"),
    "BORDERLINE": ("rgba(245, 158, 11, 0.22)", "#FDE68A"),
    "FAIR": ("rgba(148, 163, 184, 0.18)", "#E2E8F0"),
    "B-": ("rgba(245, 158, 11, 0.20)", "#FDE68A"),
    "C+": ("rgba(245, 158, 11, 0.22)", "#FDE68A"),
    "C": ("rgba(245, 158, 11, 0.24)", "#FDE68A"),
    "WATCH": ("rgba(56, 189, 248, 0.18)", "#BAE6FD"),
    "HEALTHY": ("rgba(16, 185, 129, 0.20)", "#6EE7B7"),
    "ACTIVE": ("rgba(16, 185, 129, 0.20)", "#6EE7B7"),
    "LOCKED": ("rgba(56, 189, 248, 0.24)", "#7DD3FC"),
    # Negative / caution / pass
    "PASS": ("rgba(239, 68, 68, 0.24)", "#FCA5A5"),
    "PASS (LOCK)": ("rgba(100, 116, 139, 0.22)", "#CBD5E1"),
    "FADE": ("rgba(239, 68, 68, 0.25)", "#FCA5A5"),
    "D": ("rgba(239, 68, 68, 0.24)", "#FCA5A5"),
    "D-": ("rgba(239, 68, 68, 0.28)", "#FCA5A5"),
    "F": ("rgba(239, 68, 68, 0.34)", "#FCA5A5"),
    "OUT": ("rgba(239, 68, 68, 0.30)", "#FCA5A5"),
    "INJ": ("rgba(239, 68, 68, 0.28)", "#FCA5A5"),
    "IR": ("rgba(239, 68, 68, 0.28)", "#FCA5A5"),
    "DTD": ("rgba(245, 158, 11, 0.24)", "#FDE68A"),
    "GTD": ("rgba(245, 158, 11, 0.24)", "#FDE68A"),
    "QUESTIONABLE": ("rgba(245, 158, 11, 0.24)", "#FDE68A"),
}


def _diverging_style(series: pd.Series) -> list[str]:
    """Color positive values emerald and negative values rose around zero."""
    vals = pd.to_numeric(series, errors="coerce")
    abs_vals = vals.abs().dropna()
    max_abs = float(abs_vals.max()) if not abs_vals.empty else 0.0
    styles: list[str] = []
    for v in vals:
        if pd.isna(v) or max_abs <= 1e-12 or abs(float(v)) <= 1e-12:
            styles.append("")
            continue
        t = min(1.0, abs(float(v)) / max_abs)
        alpha = 0.08 + 0.30 * (t ** 0.85)
        if float(v) > 0:
            styles.append(f"background-color: rgba(16, 185, 129, {alpha:.3f}); color: #ECFDF5;")
        else:
            styles.append(f"background-color: rgba(239, 68, 68, {alpha:.3f}); color: #FEF2F2;")
    return styles


def _sequential_style(series: pd.Series, reverse: bool = False) -> list[str]:
    """Color numeric cells sequentially from muted slate to bright sky/emerald."""
    vals = pd.to_numeric(series, errors="coerce")
    valid = vals.dropna()
    if valid.empty:
        return [""] * len(series)
    vmin = float(valid.min())
    vmax = float(valid.max())
    span = vmax - vmin
    if span <= 1e-12:
        return [""] * len(series)
    styles: list[str] = []
    for v in vals:
        if pd.isna(v):
            styles.append("")
            continue
        t = (float(v) - vmin) / span
        if reverse:
            t = 1.0 - t
        t = max(0.0, min(1.0, t))
        if t < 0.08:
            styles.append("")
        elif t < 0.50:
            u = t / 0.50
            alpha = 0.06 + 0.16 * u
            styles.append(f"background-color: rgba(56, 189, 248, {alpha:.3f}); color: #F1F5F9;")
        else:
            u = (t - 0.50) / 0.50
            alpha = 0.22 + 0.18 * u
            # Blend from sky blue toward emerald for top values
            r = int(round(56 * (1.0 - u) + 16 * u))
            g = int(round(189 * (1.0 - u) + 185 * u))
            b = int(round(248 * (1.0 - u) + 129 * u))
            styles.append(f"background-color: rgba({r}, {g}, {b}, {alpha:.3f}); color: #F8FAFC;")
    return styles


def _badge_style(series: pd.Series) -> list[str]:
    """Apply subtle semantic pill-like background tints for categorical status/verdict cells."""
    styles: list[str] = []
    for raw in series:
        if pd.isna(raw):
            styles.append("")
            continue
        txt = str(raw).strip().upper()
        matched = ""
        # Exact match first, then substring check for labels like '✅ LOCK NOW' or 'B+ (Solid)'
        if txt in _BADGE_COLORS:
            bg, fg = _BADGE_COLORS[txt]
            matched = f"background-color: {bg}; color: {fg}; font-weight: 600;"
        else:
            for key, (bg, fg) in _BADGE_COLORS.items():
                if len(key) >= 3 and key in txt:
                    matched = f"background-color: {bg}; color: {fg}; font-weight: 600;"
                    break
        styles.append(matched)
    return styles


def apply_table_gradients(
    df: pd.DataFrame,
    diverging_cols: Sequence[str] = (),
    seq_cols: Sequence[str] = (),
    reverse_cols: Sequence[str] = (),
    badge_cols: Sequence[str] = (),
):
    """Apply pure-Python dark-mode CSS background tints to a DataFrame without altering values.

    Preserves native numeric dtypes so Streamlit column sorting remains numeric.
    """
    styler = df.style
    if df.empty:
        return styler

    existing = set(df.columns)
    div_subset = [c for c in diverging_cols if c in existing]
    seq_subset = [c for c in seq_cols if c in existing and c not in div_subset]
    rev_subset = [c for c in reverse_cols if c in existing and c not in div_subset and c not in seq_subset]
    bdg_subset = [c for c in badge_cols if c in existing]

    if div_subset:
        styler = styler.apply(_diverging_style, axis=0, subset=div_subset)
    if seq_subset:
        styler = styler.apply(_sequential_style, axis=0, subset=seq_subset, reverse=False)
    if rev_subset:
        styler = styler.apply(_sequential_style, axis=0, subset=rev_subset, reverse=True)
    if bdg_subset:
        styler = styler.apply(_badge_style, axis=0, subset=bdg_subset)

    return styler


def render_table_legend(
    st_module,
    items: Iterable[tuple[str, str]],
    color_key: str | None = None,
    title: str = "ℹ️ Column Legend & Color Key",
) -> None:
    """Render a compact collapsible 2-column grid explaining table headers and color coding."""
    item_list = list(items)
    if not item_list and not color_key:
        return

    with st_module.expander(title, expanded=False):
        if color_key:
            st_module.markdown(
                f'<div style="font-size:0.82rem;color:#CBD5E1;margin-bottom:0.55rem;'
                f'padding:0.4rem 0.65rem;background:rgba(15,23,42,0.75);'
                f'border:1px solid rgba(148,163,184,0.20);border-radius:8px;">'
                f'<strong style="color:#38BDF8;">Color Key:</strong> {html.escape(color_key)}'
                f'</div>',
                unsafe_allow_html=True,
            )
        if item_list:
            cells = []
            for name, desc in item_list:
                cells.append(
                    '<div style="padding:0.32rem 0.55rem;background:rgba(15,23,42,0.55);'
                    'border:1px solid rgba(148,163,184,0.14);border-radius:6px;'
                    'font-size:0.80rem;line-height:1.35;">'
                    f'<span style="color:#38BDF8;font-weight:700;">{html.escape(str(name))}</span>'
                    f'<span style="color:#94A3B8;"> — {html.escape(str(desc))}</span>'
                    '</div>'
                )
            grid_html = (
                '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));'
                'gap:0.42rem;">' + "".join(cells) + "</div>"
            )
            st_module.markdown(grid_html, unsafe_allow_html=True)
