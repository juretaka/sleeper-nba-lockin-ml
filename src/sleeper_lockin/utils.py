"""Shared normalization, scoring, and helper utilities."""

from __future__ import annotations

import re
import unicodedata
from typing import Mapping

import numpy as np
import pandas as pd

DEFAULT_SCORING: dict[str, float] = {
    "pts": 0.5,
    "reb": 1.0,
    "ast": 1.0,
    "stl": 2.0,
    "blk": 2.0,
    "to": -1.0,
    "tpm": 0.5,
    "dd": 1.0,
    "td": 2.0,
    "bonus_pt_40p": 2.0,
    "bonus_pt_50p": 2.0,
    "ff": -2.0,
    "tf": -2.0,
}

TEAM_ABBR_MAP: dict[str, str] = {
    "NY": "NYK",
    "NYK": "NYK",
    "SA": "SAS",
    "SAS": "SAS",
    "SAN": "SAS",
    "GS": "GSW",
    "GSW": "GSW",
    "NO": "NOP",
    "NOP": "NOP",
    "NOR": "NOP",
    "WSH": "WAS",
    "WAS": "WAS",
    "UTAH": "UTA",
    "UTA": "UTA",
    "UTH": "UTA",
    "PHO": "PHX",
    "PHX": "PHX",
    "BRK": "BKN",
    "BKN": "BKN",
    "CHO": "CHA",
    "CHA": "CHA",
}

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def normalize_team(abbr: str | None) -> str:
    """Normalize ESPN/Sleeper/Basketball-Reference team codes to canonical 3-letter NBA codes."""
    if not abbr:
        return ""
    cleaned = abbr.strip().upper()
    return TEAM_ABBR_MAP.get(cleaned, cleaned)


def normalize_name(name: str | None) -> str:
    """ASCII-fold and canonicalize player names across ESPN and Sleeper."""
    if not name:
        return ""
    ascii_str = (
        unicodedata.normalize("NFKD", str(name))
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    ascii_str = ascii_str.replace(".", "").replace("'", "").replace("\u2019", "")
    ascii_str = re.sub(r"[^a-z0-9\s]", " ", ascii_str)
    tokens = [t for t in ascii_str.split() if t]
    if len(tokens) >= 3 and tokens[-1] in _SUFFIXES:
        tokens = tokens[:-1]
    return " ".join(tokens)


def calc_fpts_vec(
    df: pd.DataFrame, scoring: Mapping[str, float] | None = None
) -> np.ndarray:
    """Compute vectorized Sleeper fantasy points from boxscore stat columns."""
    sc = dict(DEFAULT_SCORING)
    if scoring:
        sc.update({k: float(v) for k, v in scoring.items() if v is not None})

    def col(name: str) -> np.ndarray:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        return np.zeros(len(df), dtype=float)

    pts = col("pts")
    reb = col("reb")
    ast = col("ast")
    stl = col("stl")
    blk = col("blk")
    fg3m = col("fg3m") if "fg3m" in df.columns else col("tpm")
    tov = col("tov") if "tov" in df.columns else col("to")

    dd_cats = (
        (pts >= 10).astype(int)
        + (reb >= 10).astype(int)
        + (ast >= 10).astype(int)
        + (stl >= 10).astype(int)
        + (blk >= 10).astype(int)
    )

    total = (
        sc.get("pts", 0.5) * pts
        + sc.get("reb", 1.0) * reb
        + sc.get("ast", 1.0) * ast
        + sc.get("stl", 2.0) * stl
        + sc.get("blk", 2.0) * blk
        + sc.get("tpm", 0.5) * fg3m
        + sc.get("to", -1.0) * tov
        + sc.get("dd", 1.0) * (dd_cats >= 2).astype(float)
        + sc.get("td", 2.0) * (dd_cats >= 3).astype(float)
        + sc.get("bonus_pt_40p", 2.0) * (pts >= 40).astype(float)
        + sc.get("bonus_pt_50p", 2.0) * (pts >= 50).astype(float)
    )

    # Optional extra stats if present in custom leagues
    for stat_key, col_name in (
        ("fgm", "fgm"),
        ("fga", "fga"),
        ("ftm", "ftm"),
        ("fta", "fta"),
        ("oreb", "oreb"),
        ("dreb", "dreb"),
        ("pf", "pf"),
        ("ff", "ff"),
        ("tf", "tf"),
    ):
        if sc.get(stat_key, 0.0) != 0.0 and col_name in df.columns:
            total += sc[stat_key] * col(col_name)

    if sc.get("fgmi", 0.0) != 0.0 and "fga" in df.columns and "fgm" in df.columns:
        total += sc["fgmi"] * np.maximum(0.0, col("fga") - col("fgm"))
    if sc.get("ftmi", 0.0) != 0.0 and "fta" in df.columns and "ftm" in df.columns:
        total += sc["ftmi"] * np.maximum(0.0, col("fta") - col("ftm"))

    return total


def tier_bucket(avg_arr: np.ndarray) -> np.ndarray:
    """Map season average FPTS to 4 calibration tiers: Bench(0), Rotation(1), Starter(2), Star(3)."""
    return np.where(
        avg_arr < 12.0,
        0,
        np.where(avg_arr < 22.0, 1, np.where(avg_arr < 32.0, 2, 3)),
    )


def tier_label(avg_fpts: float) -> str:
    if avg_fpts < 12.0:
        return "Bench (<12)"
    if avg_fpts < 22.0:
        return "Rotation (12-22)"
    if avg_fpts < 32.0:
        return "Starter (22-32)"
    return "Star (32+)"
