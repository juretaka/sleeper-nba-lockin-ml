"""Automated ESPN NBA boxscore, Vegas odds, and schedule ingestion."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from sleeper_lockin.utils import normalize_name, normalize_team

SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={yyyymmdd}"
SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}"
USER_AGENT = "sleeper-nba-lockin-ml/0.6"

REQUIRED_V6_COLS = {"starter", "pos_bucket", "vegas_total", "team_spread"}

BOXSCORE_COLUMNS = [
    "game_id",
    "game_date",
    "season",
    "player_id",
    "player_name",
    "player_key",
    "team",
    "opponent",
    "home",
    "starter",
    "pos_bucket",
    "minutes",
    "pts",
    "reb",
    "ast",
    "stl",
    "blk",
    "fg3m",
    "tov",
    "fgm",
    "fga",
    "ftm",
    "fta",
    "is_nba_cup",
    "vegas_total",
    "team_spread",
]


def _get_json(url: str, timeout: int = 25, retries: int = 3) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"ESPN request failed for {url}: {last_err}")


def _parse_made_att(val: str) -> tuple[float, float]:
    if not val or "-" not in str(val):
        return 0.0, 0.0
    parts = str(val).split("-", 1)
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return 0.0, 0.0


def _parse_minutes(val: Any) -> float:
    if val is None:
        return 0.0
    s = str(val).strip()
    if not s or s in {"--", "DNP"}:
        return 0.0
    if ":" in s:
        mm, ss = s.split(":", 1)
        try:
            return float(mm) + float(ss) / 60.0
        except ValueError:
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _parse_float(val: Any) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _pos_bucket(pos_abbr: str | None) -> str:
    p = (pos_abbr or "").strip().upper()
    if p == "C":
        return "C"
    if p in {"PG", "SG", "G"}:
        return "G"
    return "F"


def _parse_espn_odds(
    odds_obj: dict[str, Any] | None,
    home_team: str = "",
    away_team: str = "",
) -> tuple[float, float]:
    """Extract (vegas_total, home_spread) where negative home_spread means home is favored."""
    if not isinstance(odds_obj, dict):
        return 226.0, 0.0

    ou_raw = odds_obj.get("overUnder")
    vegas_total = 226.0
    if ou_raw is not None:
        try:
            ou_val = float(ou_raw)
            if 150.0 <= ou_val <= 300.0:
                vegas_total = ou_val
        except (TypeError, ValueError):
            pass

    spread_raw = odds_obj.get("spread")
    home_spread = 0.0
    if spread_raw is not None:
        try:
            sp_val = float(spread_raw)
            home_fav = bool((odds_obj.get("homeTeamOdds") or {}).get("favorite", False))
            away_fav = bool((odds_obj.get("awayTeamOdds") or {}).get("favorite", False))
            if home_fav and not away_fav:
                home_spread = -abs(sp_val)
            elif away_fav and not home_fav:
                home_spread = abs(sp_val)
            else:
                details = str(odds_obj.get("details") or "").upper()
                if home_team and details.startswith(home_team.upper()):
                    home_spread = -abs(sp_val)
                elif away_team and details.startswith(away_team.upper()):
                    home_spread = abs(sp_val)
                else:
                    home_spread = sp_val
        except (TypeError, ValueError):
            pass

    return vegas_total, home_spread


def _date_range(start_str: str, end_str: str) -> list[str]:
    d0 = datetime.strptime(start_str, "%Y-%m-%d").date()
    d1 = datetime.strptime(end_str, "%Y-%m-%d").date()
    out: list[str] = []
    cur = d0
    while cur <= d1:
        out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def fetch_scoreboard(date_str: str) -> list[dict[str, Any]]:
    """Fetch NBA games + Vegas odds for YYYY-MM-DD (excludes preseason/All-Star)."""
    ymd = date_str.replace("-", "")
    data = _get_json(SCOREBOARD_URL.format(yyyymmdd=ymd))
    games: list[dict[str, Any]] = []
    for ev in data.get("events", []):
        season_type = int(ev.get("season", {}).get("type", 2) or 2)
        ev_name = str(ev.get("name") or "")
        if season_type == 1 or season_type == 4 or "All-Star" in ev_name:
            continue
        comp = (ev.get("competitions") or [{}])[0]
        comps = comp.get("competitors") or []
        if len(comps) != 2:
            continue
        home_comp = next((c for c in comps if c.get("homeAway") == "home"), comps[0])
        away_comp = next((c for c in comps if c.get("homeAway") == "away"), comps[1])
        home_team = normalize_team(home_comp["team"]["abbreviation"])
        away_team = normalize_team(away_comp["team"]["abbreviation"])

        odds_list = comp.get("odds") or []
        vegas_total, home_spread = _parse_espn_odds(
            odds_list[0] if odds_list else None,
            home_team=home_team,
            away_team=away_team,
        )

        notes = " ".join(str(n.get("headline", "")) for n in (comp.get("notes") or []))
        is_cup = 1.0 if ("Cup" in notes or "Emirates" in notes or "Cup" in ev_name) else 0.0
        status_type = comp.get("status", {}).get("type", {})
        games.append(
            {
                "game_id": str(ev["id"]),
                "game_date": date_str,
                "tipoff_utc": str(ev.get("date") or ""),
                "home_team": home_team,
                "away_team": away_team,
                "completed": bool(status_type.get("completed", False)),
                "status_name": str(status_type.get("name", "")),
                "is_nba_cup": is_cup,
                "vegas_total": vegas_total,
                "home_spread": home_spread,
            }
        )
    return games


def fetch_game_boxscore(game_meta: dict[str, Any], season_label: int) -> list[dict[str, Any]]:
    """Fetch and parse player boxscores, starter flags, positions, and pickcenter odds."""
    gid = str(game_meta["game_id"])
    data = _get_json(SUMMARY_URL.format(event_id=gid))
    home_team = game_meta["home_team"]
    away_team = game_meta["away_team"]

    pickcenter = data.get("pickcenter") or []
    if pickcenter:
        vegas_total, home_spread = _parse_espn_odds(
            pickcenter[0], home_team=home_team, away_team=away_team
        )
    else:
        vegas_total = float(game_meta.get("vegas_total", 226.0))
        home_spread = float(game_meta.get("home_spread", 0.0))

    ff_by_pid: dict[str, float] = {}
    tf_by_pid: dict[str, float] = {}
    for play in data.get("plays") or []:
        if not isinstance(play, dict):
            continue
        tname = str((play.get("type") or {}).get("text") or "").lower()
        txt = str(play.get("text") or "").lower()
        if "free throw" in tname or "free throw" in txt:
            continue
        parts = play.get("participants") or []
        if not parts or not isinstance(parts[0], dict):
            continue
        aid = str(((parts[0].get("athlete") or {}).get("id")) or "").strip()
        if not aid:
            continue
        if "flagrant foul" in tname or "flagrant foul" in txt:
            ff_by_pid[aid] = ff_by_pid.get(aid, 0.0) + 1.0
        elif "technical foul" in tname and not any(
            k in tname or k in txt for k in ("3-seconds", "3 seconds", "delay", "coach", "bench", "hanging")
        ):
            tf_by_pid[aid] = tf_by_pid.get(aid, 0.0) + 1.0

    box_players = (data.get("boxscore") or {}).get("players") or []
    rows: list[dict[str, Any]] = []

    for team_block in box_players:
        tm = normalize_team((team_block.get("team") or {}).get("abbreviation"))
        opp = away_team if tm == home_team else home_team
        is_home = 1.0 if tm == home_team else 0.0
        team_spread = home_spread if is_home == 1.0 else -home_spread

        stats_list = team_block.get("statistics") or []
        if not stats_list:
            continue
        stat_obj = stats_list[0]
        labels = [str(x).upper() for x in (stat_obj.get("labels") or [])]
        idx = {lbl: i for i, lbl in enumerate(labels)}

        for entry in stat_obj.get("athletes") or []:
            if entry.get("didNotPlay"):
                continue
            raw_stats = entry.get("stats") or []
            if not raw_stats:
                continue
            mins = _parse_minutes(raw_stats[idx["MIN"]]) if "MIN" in idx and idx["MIN"] < len(raw_stats) else 0.0
            if mins <= 0.0:
                continue
            ath = entry.get("athlete") or {}
            pname = str(ath.get("displayName") or "").strip()
            pid = str(ath.get("id") or normalize_name(pname))
            if not pname:
                continue

            pos_abbr = (ath.get("position") or {}).get("abbreviation")
            is_starter = 1.0 if entry.get("starter") else 0.0

            def val(lbl: str) -> str:
                i = idx.get(lbl, -1)
                return str(raw_stats[i]) if 0 <= i < len(raw_stats) else "0"

            fgm, fga = _parse_made_att(val("FG"))
            fg3m, _ = _parse_made_att(val("3PT"))
            ftm, fta = _parse_made_att(val("FT"))

            rows.append(
                {
                    "game_id": gid,
                    "game_date": game_meta["game_date"],
                    "season": int(season_label),
                    "player_id": pid,
                    "player_name": pname,
                    "player_key": normalize_name(pname),
                    "team": tm,
                    "opponent": opp,
                    "home": is_home,
                    "starter": is_starter,
                    "pos_bucket": _pos_bucket(pos_abbr),
                    "minutes": mins,
                    "pts": _parse_float(val("PTS")),
                    "reb": _parse_float(val("REB")),
                    "ast": _parse_float(val("AST")),
                    "stl": _parse_float(val("STL")),
                    "blk": _parse_float(val("BLK")),
                    "fg3m": fg3m,
                    "tov": _parse_float(val("TO")),
                    "fgm": fgm,
                    "fga": fga,
                    "ftm": ftm,
                    "fta": fta,
                    "ff": float(ff_by_pid.get(pid, 0.0)),
                    "tf": float(tf_by_pid.get(pid, 0.0)),
                    "is_nba_cup": float(game_meta.get("is_nba_cup", 0.0)),
                    "vegas_total": vegas_total,
                    "team_spread": team_spread,
                }
            )
    return rows


def sync_season_game_logs(
    season_label: int,
    start_date: str,
    end_date: str,
    parquet_path: Path,
    cache_dir: Path | None = None,
    max_workers: int = 12,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Incrementally sync completed ESPN boxscores into a Parquet file (auto-upgrades old schemas)."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    if parquet_path.exists() and not force_refresh:
        try:
            existing = pd.read_parquet(parquet_path, use_threads=False)
        except TypeError:
            existing = pd.read_parquet(parquet_path)
        if not REQUIRED_V6_COLS.issubset(set(existing.columns)):
            force_refresh = True

    if parquet_path.exists() and not force_refresh:
        try:
            existing = pd.read_parquet(parquet_path, use_threads=False)
        except TypeError:
            existing = pd.read_parquet(parquet_path)
        existing["game_date"] = pd.to_datetime(existing["game_date"])
        existing_gids = set(existing["game_id"].astype(str))
        existing_dates = set(existing["game_date"].dt.strftime("%Y-%m-%d"))
    else:
        existing = pd.DataFrame(columns=BOXSCORE_COLUMNS)
        existing["game_date"] = pd.to_datetime(existing["game_date"])
        existing_gids = set()
        existing_dates = set()

    empty_cache_path = (
        cache_dir / f"espn_empty_dates_{season_label}.json" if cache_dir else None
    )
    empty_dates: set[str] = set()
    if empty_cache_path and empty_cache_path.exists() and not force_refresh:
        empty_dates = set(json.loads(empty_cache_path.read_text(encoding="utf-8")))

    today_str = date.today().strftime("%Y-%m-%d")
    all_dates = _date_range(start_date, end_date)
    cutoff_recheck = (date.today() - timedelta(days=2)).strftime("%Y-%m-%d")
    dates_to_check = (
        all_dates
        if force_refresh
        else [
            d
            for d in all_dates
            if (d not in existing_dates and d not in empty_dates) or d >= cutoff_recheck
        ]
    )

    if not dates_to_check:
        return existing

    completed_games: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_to_date = {pool.submit(fetch_scoreboard, d): d for d in dates_to_check}
        for fut in as_completed(fut_to_date):
            d = fut_to_date[fut]
            games = fut.result()
            if not games and d < today_str:
                empty_dates.add(d)
            for g in games:
                if g["completed"] and g["game_id"] not in existing_gids:
                    completed_games.append(g)

    if empty_cache_path:
        empty_cache_path.parent.mkdir(parents=True, exist_ok=True)
        empty_cache_path.write_text(json.dumps(sorted(empty_dates)), encoding="utf-8")

    if not completed_games:
        return existing

    new_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(fetch_game_boxscore, g, season_label) for g in completed_games]
        for fut in as_completed(futs):
            new_rows.extend(fut.result())

    if not new_rows:
        return existing

    new_df = pd.DataFrame(new_rows)
    new_df["game_date"] = pd.to_datetime(new_df["game_date"])

    if len(existing) > 0 and not force_refresh:
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined["game_id"] = combined["game_id"].astype(str)
    combined["player_id"] = combined["player_id"].astype(str)
    combined = (
        combined.drop_duplicates(subset=["game_id", "player_id"], keep="last")
        .sort_values(["game_date", "game_id", "player_id"])
        .reset_index(drop=True)
    )
    combined.to_parquet(parquet_path, index=False)
    return combined


def fetch_schedule_range(
    start_date: str,
    end_date: str,
    cache_path: Path | None = None,
    cache_ttl_hours: float = 4.0,
    max_workers: int = 10,
) -> pd.DataFrame:
    """Fetch team-level NBA schedule + Vegas lines for [start_date, end_date]."""
    if cache_path and cache_path.exists():
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
        if age_hours < cache_ttl_hours:
            try:
                df_cached = pd.read_parquet(cache_path, use_threads=False)
            except TypeError:
                df_cached = pd.read_parquet(cache_path)
            if {"vegas_total", "team_spread", "tipoff_utc"}.issubset(set(df_cached.columns)):
                df_cached["game_date"] = pd.to_datetime(df_cached["game_date"])
                return df_cached

    dates = _date_range(start_date, end_date)
    games: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(fetch_scoreboard, d) for d in dates]
        for fut in as_completed(futs):
            games.extend(fut.result())

    team_rows: list[dict[str, Any]] = []
    for g in games:
        vt = float(g.get("vegas_total", 226.0))
        hsp = float(g.get("home_spread", 0.0))
        tip_utc = str(g.get("tipoff_utc") or "")
        team_rows.append(
            {
                "game_id": g["game_id"],
                "game_date": g["game_date"],
                "tipoff_utc": tip_utc,
                "team": g["home_team"],
                "opponent": g["away_team"],
                "home": 1.0,
                "is_nba_cup": g["is_nba_cup"],
                "completed": g["completed"],
                "status_name": g["status_name"],
                "vegas_total": vt,
                "team_spread": hsp,
            }
        )
        team_rows.append(
            {
                "game_id": g["game_id"],
                "game_date": g["game_date"],
                "tipoff_utc": tip_utc,
                "team": g["away_team"],
                "opponent": g["home_team"],
                "home": 0.0,
                "is_nba_cup": g["is_nba_cup"],
                "completed": g["completed"],
                "status_name": g["status_name"],
                "vegas_total": vt,
                "team_spread": -hsp,
            }
        )

    df = pd.DataFrame(team_rows)
    if len(df) > 0:
        df["game_date"] = pd.to_datetime(df["game_date"])
        df = df.sort_values(["game_date", "game_id", "team"]).reset_index(drop=True)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
    return df
