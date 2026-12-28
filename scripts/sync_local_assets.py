#!/usr/bin/env python3
"""Download and bundle local NBA team logo PNGs and transparent player cutout WebPs."""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAYERS_JSON = REPO_ROOT / "data" / "cache" / "sleeper_players.json"
ASSETS_DIR = REPO_ROOT / "src" / "sleeper_lockin" / "web" / "static" / "assets"
LOGOS_DIR = ASSETS_DIR / "logos"
PLAYERS_DIR = ASSETS_DIR / "players"

NBA_TEAMS = [
    "atl", "bos", "bkn", "cha", "chi", "cle", "dal", "den", "det", "gsw",
    "hou", "ind", "lac", "lal", "mem", "mia", "mil", "min", "nop", "nyk",
    "okc", "orl", "phi", "phx", "por", "sac", "sas", "tor", "uta", "was",
]

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; sleeper-nba-lockin-asset-sync/1.0)"}


def _fetch_bytes(url: str, timeout: float = 10.0) -> bytes | None:
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return resp.read()
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
        return None
    return None


def _sync_logo(team: str, force: bool) -> tuple[str, str]:
    out = LOGOS_DIR / f"{team}.png"
    if not force and out.exists() and out.stat().st_size > 100:
        return (team, "skipped")
    url = f"https://sleepercdn.com/images/team_logos/nba/{team}.png"
    raw = _fetch_bytes(url, timeout=10.0)
    if not raw or len(raw) < 100:
        return (team, "missing")
    out.write_bytes(raw)
    return (team, "ok")


def _sync_player(pid: str, force: bool) -> tuple[str, str]:
    out = PLAYERS_DIR / f"{pid}.webp"
    if not force and out.exists() and out.stat().st_size > 100:
        return (pid, "skipped")
    url = f"https://sleepercdn.com/content/nba/players/{pid}.jpg"
    raw = _fetch_bytes(url, timeout=10.0)
    if not raw or len(raw) < 100:
        return (pid, "missing")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            rgba = im.convert("RGBA") if im.mode != "RGBA" else im
            buf = io.BytesIO()
            rgba.save(buf, format="WEBP", quality=82, method=6)
            out.write_bytes(buf.getvalue())
    except Exception:
        return (pid, "err")
    return (pid, "ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent download threads")
    args = parser.parse_args()

    LOGOS_DIR.mkdir(parents=True, exist_ok=True)
    PLAYERS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Sync 30 NBA team logos
    logo_stats: dict[str, int] = {"ok": 0, "skipped": 0, "missing": 0}
    with ThreadPoolExecutor(max_workers=min(10, args.workers)) as pool:
        futs = [pool.submit(_sync_logo, t, args.force) for t in NBA_TEAMS]
        for fut in as_completed(futs):
            _, st = fut.result()
            logo_stats[st] = logo_stats.get(st, 0) + 1
    print(f"Team logos: {logo_stats}")

    # 2. Load active NBA player IDs from cached Sleeper DB
    if not PLAYERS_JSON.exists():
        print(f"ERROR: {PLAYERS_JSON} not found. Run data sync first.", file=sys.stderr)
        return 1
    players_db = json.loads(PLAYERS_JSON.read_text(encoding="utf-8"))
    pids = sorted(
        str(pid).strip()
        for pid, meta in players_db.items()
        if isinstance(meta, dict)
        and meta.get("team")
        and meta.get("active", True)
        and str(pid).strip().replace("_", "").replace("-", "").isalnum()
    )
    print(f"Active players with team to sync: {len(pids)}")

    player_stats: dict[str, int] = {"ok": 0, "skipped": 0, "missing": 0, "err": 0}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_sync_player, pid, args.force) for pid in pids]
        for idx, fut in enumerate(as_completed(futs), 1):
            _, st = fut.result()
            player_stats[st] = player_stats.get(st, 0) + 1
            if idx % 100 == 0 or idx == len(pids):
                print(f"  progress {idx}/{len(pids)}: {player_stats}")

    logo_bytes = sum(p.stat().st_size for p in LOGOS_DIR.glob("*.png"))
    player_bytes = sum(p.stat().st_size for p in PLAYERS_DIR.glob("*.webp"))
    total_mb = (logo_bytes + player_bytes) / (1024 * 1024)
    print(
        f"Done! Logos: {len(list(LOGOS_DIR.glob('*.png')))} ({logo_bytes / 1024:.1f} KB) | "
        f"Players: {len(list(PLAYERS_DIR.glob('*.webp')))} ({player_bytes / (1024 * 1024):.2f} MB) | "
        f"Total: {total_mb:.2f} MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
