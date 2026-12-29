"""Sleeper NBA API client and league snapshot builder."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from sleeper_lockin.utils import DEFAULT_SCORING, normalize_name, normalize_team

BASE_URL = "https://api.sleeper.app/v1"
USER_AGENT = "sleeper-nba-lockin-ml/0.5 (https://github.com/juretaka/sleeper-nba-lockin-ml)"


@dataclass
class PlayerInfo:
    player_id: str
    full_name: str
    player_key: str
    team: str
    fantasy_positions: tuple[str, ...]
    injury_status: str | None
    status: str | None
    age: float | None = None
    birth_date: str | None = None
    years_exp: int | None = None
    height_in: float | None = None
    weight_lb: float | None = None
    injury_body_part: str | None = None
    injury_notes: str | None = None


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


def _opt_int(val: Any) -> int | None:
    fv = _opt_float(val)
    if fv is None:
        return None
    return int(round(fv))


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s or None


def build_player_bio_map_from_db(players_db: Mapping[str, PlayerInfo]) -> dict[str, dict[str, Any]]:
    """Build player_key -> bio/injury metadata dict, preferring ACT/rostered entries on collisions."""
    out: dict[str, dict[str, Any]] = {}
    ranks: dict[str, tuple[int, int, int]] = {}
    for info in players_db.values():
        pk = info.player_key
        if not pk:
            continue
        rk = (
            1 if info.status == "ACT" else 0,
            1 if info.team else 0,
            1 if info.birth_date else 0,
        )
        if pk not in out or rk > ranks[pk]:
            ranks[pk] = rk
            out[pk] = {
                "age": info.age,
                "birth_date": info.birth_date,
                "years_exp": info.years_exp,
                "height_in": info.height_in,
                "weight_lb": info.weight_lb,
                "injury_body_part": info.injury_body_part,
                "injury_notes": info.injury_notes,
            }
    return out


def load_player_bio_map(cache_dir: Path | None) -> dict[str, dict[str, Any]]:
    """Load player_key -> bio metadata from cached sleeper_players.json without network access."""
    if cache_dir is None:
        return {}
    cache_path = cache_dir / "sleeper_players.json"
    if not cache_path.exists():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    ranks: dict[str, tuple[int, int, int]] = {}
    for p in raw.values():
        if not isinstance(p, dict):
            continue
        full_name = p.get("full_name") or f"{p.get('first_name', '')} {p.get('last_name', '')}".strip()
        if not full_name:
            continue
        pk = normalize_name(full_name)
        if not pk:
            continue
        birth_date = _opt_str(p.get("birth_date"))
        team = normalize_team(p.get("team"))
        rk = (
            1 if p.get("status") == "ACT" else 0,
            1 if team else 0,
            1 if birth_date else 0,
        )
        if pk not in out or rk > ranks[pk]:
            ranks[pk] = rk
            out[pk] = {
                "age": _opt_float(p.get("age")),
                "birth_date": birth_date,
                "years_exp": _opt_int(p.get("years_exp")),
                "height_in": _opt_float(p.get("height")),
                "weight_lb": _opt_float(p.get("weight")),
                "injury_body_part": _opt_str(p.get("injury_body_part")),
                "injury_notes": _opt_str(p.get("injury_notes")),
            }
    return out


@dataclass
class TeamState:
    roster_id: int
    owner_id: str
    display_name: str
    wins: int
    losses: int
    ties: int
    fpts: float
    fpts_against: float
    players: list[str]
    starters: list[str]
    reserve: list[str]
    players_points: dict[str, float]
    matchup_id: int | None
    points: float


@dataclass
class LeagueSnapshot:
    league_id: str
    league_name: str
    season: str
    week: int
    season_start_date: str
    playoff_week_start: int
    playoff_teams: int
    num_teams: int
    roster_positions: list[str]
    scoring_settings: dict[str, float]
    teams: dict[int, TeamState]
    players_db: dict[str, PlayerInfo]
    rostered_ids: set[str]
    free_agent_ids: list[str]
    injured_out_keys_by_team: dict[str, set[str]]
    added_at_by_roster: dict[int, dict[str, int]] = field(default_factory=dict)
    live_week: int = 1
    week_player_games: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def find_team_by_username(self, username: str) -> TeamState:
        target = username.strip().lower()
        for t in self.teams.values():
            if t.display_name.strip().lower() == target:
                return t
        for t in self.teams.values():
            if target in t.display_name.strip().lower():
                return t
        available = ", ".join(t.display_name for t in self.teams.values())
        raise ValueError(f"User '{username}' not found in league. Available: {available}")

    def find_opponent(self, roster_id: int) -> TeamState | None:
        me = self.teams[roster_id]
        if me.matchup_id is None:
            return None
        for t in self.teams.values():
            if t.roster_id != roster_id and t.matchup_id == me.matchup_id:
                return t
        return None


class SleeperClient:
    """Thin resilient client for the public read-only Sleeper API."""

    def __init__(self, cache_dir: Path | None = None, timeout: int = 25) -> None:
        self.cache_dir = cache_dir
        self.timeout = timeout

    def _get_json(self, path: str, retries: int = 3, base_url: str = BASE_URL) -> Any:
        url = f"{base_url.rstrip('/')}/{path.lstrip('/')}"
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt < retries - 1:
                    time.sleep(0.8 * (2**attempt))
        raise RuntimeError(f"Failed to fetch Sleeper endpoint {url}: {last_err}")

    def get_nba_state(self) -> dict[str, Any]:
        return self._get_json("state/nba")

    def get_user(self, username: str) -> dict[str, Any] | None:
        handle = urllib.parse.quote(str(username or "").strip(), safe="")
        if not handle:
            return None
        try:
            raw = self._get_json(f"user/{handle}")
        except RuntimeError:
            return None
        return raw if isinstance(raw, dict) and raw.get("user_id") else None

    def get_user_nba_leagues(self, username: str, season: str | int | None = None) -> dict[str, Any]:
        clean = str(username or "").strip()
        user_obj = self.get_user(clean)
        if user_obj is None:
            raise ValueError(f"Sleeper user '{clean}' not found.")
        user_id = str(user_obj["user_id"])
        explicit_season = season is not None and str(season).strip() != ""
        used_season = str(season).strip() if explicit_season else str((self.get_nba_state() or {}).get("season") or "")
        leagues_raw = self._get_json(f"user/{user_id}/leagues/nba/{used_season}") if used_season else []
        if (not leagues_raw) and (not explicit_season) and used_season.isdigit():
            prev_season = str(int(used_season) - 1)
            prev_leagues = self._get_json(f"user/{user_id}/leagues/nba/{prev_season}")
            if prev_leagues:
                used_season = prev_season
                leagues_raw = prev_leagues
        leagues_out: list[dict[str, Any]] = []
        for lg in leagues_raw if isinstance(leagues_raw, list) else []:
            if not isinstance(lg, dict) or not lg.get("league_id"):
                continue
            settings = lg.get("settings") or {}
            leagues_out.append(
                {
                    "league_id": str(lg["league_id"]),
                    "name": str(lg.get("name") or f"League {lg['league_id']}"),
                    "season": str(lg.get("season") or used_season),
                    "total_rosters": int(lg.get("total_rosters") or 0),
                    "status": str(lg.get("status") or ""),
                    "is_lockin": bool(settings.get("game_pick_type") or settings.get("type") == 2),
                }
            )
        return {
            "user_id": user_id,
            "username": str(user_obj.get("username") or clean),
            "display_name": str(user_obj.get("display_name") or user_obj.get("username") or clean),
            "season": used_season,
            "leagues": leagues_out,
        }

    def get_league(self, league_id: str) -> dict[str, Any]:
        return self._get_json(f"league/{league_id}")

    def get_users(self, league_id: str) -> list[dict[str, Any]]:
        return self._get_json(f"league/{league_id}/users")

    def get_rosters(self, league_id: str) -> list[dict[str, Any]]:
        return self._get_json(f"league/{league_id}/rosters")

    def get_matchups(self, league_id: str, week: int) -> list[dict[str, Any]]:
        return self._get_json(f"league/{league_id}/matchups/{week}")

    def get_transactions(self, league_id: str, week: int) -> list[dict[str, Any]]:
        return self._get_json(f"league/{league_id}/transactions/{week}")

    def get_league_drafts(self, league_id: str) -> list[dict[str, Any]]:
        return self._get_json(f"league/{league_id}/drafts")

    def get_draft_picks(self, draft_id: str) -> list[dict[str, Any]]:
        return self._get_json(f"draft/{draft_id}/picks")

    def get_season_adp_projections(
        self,
        season: str,
        scoring: Mapping[str, float] | None = None,
        cache_ttl_hours: float = 24.0,
    ) -> dict[str, dict[str, float | None]]:
        """Fetch Sleeper preseason redraft ADP (`adp_std`) and preseason projected FPTS."""
        cache_path = (
            self.cache_dir / f"sleeper_adp_{season}.json" if self.cache_dir else None
        )
        raw: list[dict[str, Any]]
        if cache_path and cache_path.exists():
            age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
            if age_hours < cache_ttl_hours:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
            else:
                raw = self._get_json(
                    f"projections/nba/{season}?season_type=regular",
                    base_url="https://api.sleeper.app",
                )
                cache_path.write_text(json.dumps(raw), encoding="utf-8")
        else:
            raw = self._get_json(
                f"projections/nba/{season}?season_type=regular",
                base_url="https://api.sleeper.app",
            )
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(raw), encoding="utf-8")

        sc = dict(DEFAULT_SCORING)
        if scoring:
            sc.update({k: float(v) for k, v in scoring.items() if v is not None})

        out: dict[str, dict[str, float | None]] = {}
        for row in raw:
            pid = str(row.get("player_id") or "")
            stats = row.get("stats") or {}
            if not pid or not isinstance(stats, dict):
                continue
            adp_std_raw = stats.get("adp_std")
            adp_dyn_raw = stats.get("adp_dynasty")
            adp_std = float(adp_std_raw) if adp_std_raw is not None and float(adp_std_raw) < 900.0 else None
            adp_dyn = float(adp_dyn_raw) if adp_dyn_raw is not None and float(adp_dyn_raw) < 900.0 else None

            if "pts" in stats:
                proj_fpts = (
                    sc.get("pts", 0.5) * float(stats.get("pts", 0.0) or 0.0)
                    + sc.get("reb", 1.0) * float(stats.get("reb", 0.0) or 0.0)
                    + sc.get("ast", 1.0) * float(stats.get("ast", 0.0) or 0.0)
                    + sc.get("stl", 2.0) * float(stats.get("stl", 0.0) or 0.0)
                    + sc.get("blk", 2.0) * float(stats.get("blk", 0.0) or 0.0)
                    + sc.get("to", -1.0) * float(stats.get("to", 0.0) or 0.0)
                    + sc.get("tpm", 0.5) * float(stats.get("tpm", 0.0) or 0.0)
                    + sc.get("dd", 1.0) * float(stats.get("dd", 0.0) or 0.0)
                    + sc.get("td", 2.0) * float(stats.get("td", 0.0) or 0.0)
                )
            else:
                proj_fpts = None

            out[pid] = {
                "adp_std": adp_std,
                "adp_dynasty": adp_dyn,
                "preseason_proj_fpts": round(proj_fpts, 2) if proj_fpts is not None else None,
            }
        return out

    def get_week_player_stats(
        self,
        season: str | int,
        week: int,
        scoring: Mapping[str, float] | None = None,
        cache_ttl_hours: float = 0.08,
    ) -> dict[str, list[dict[str, Any]]]:
        """Fetch official Sleeper per-game NBA stats (including ff/tf/bonuses) for a scoring week."""
        cache_path = (
            (self.cache_dir / f"sleeper_stats_wk_{season}_{week}.json")
            if self.cache_dir
            else None
        )
        raw: Any = None
        if cache_path and cache_path.exists():
            age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
            if age_hours < cache_ttl_hours:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if raw is None:
            raw = self._get_json(
                f"stats/nba/{season}/{int(week)}?season_type=regular",
                base_url="https://api.sleeper.com",
            )
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(raw), encoding="utf-8")

        sc = dict(DEFAULT_SCORING)
        if scoring:
            sc.update({k: float(v) for k, v in scoring.items() if v is not None})

        grouped: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
        for row in raw if isinstance(raw, list) else []:
            if not isinstance(row, dict):
                continue
            pid = str(row.get("player_id") or "").strip()
            st = row.get("stats") or {}
            if not pid or not isinstance(st, dict) or not st:
                continue
            mins = float(st.get("min", 0.0) or 0.0)
            if mins <= 0.0:
                continue
            date_str = str(row.get("date") or "").strip()[:10]
            if not date_str:
                continue
            opp = normalize_team(row.get("opponent"))
            tm = normalize_team(row.get("team") or (row.get("player") or {}).get("team"))
            fpts = round(
                sum(float(st.get(k, 0.0) or 0.0) * float(w) for k, w in sc.items()),
                1,
            )
            gid = str(row.get("game_id") or "").strip()
            dedup_key = (date_str, opp or gid)
            grouped.setdefault(pid, {})[dedup_key] = {
                "game_id": gid,
                "date": date_str,
                "team": tm,
                "opponent": opp,
                "fpts": fpts,
                "ff": float(st.get("ff", 0.0) or 0.0),
                "tf": float(st.get("tf", 0.0) or 0.0),
            }

        out: dict[str, list[dict[str, Any]]] = {}
        for pid, by_key in grouped.items():
            games_sorted = sorted(by_key.values(), key=lambda g: (g["date"], g["game_id"]))
            out[pid] = games_sorted
        return out

    _SLEEPER_PLAYER_FIELDS = (
        "full_name",
        "first_name",
        "last_name",
        "team",
        "fantasy_positions",
        "position",
        "injury_status",
        "status",
        "age",
        "birth_date",
        "years_exp",
        "height",
        "weight",
        "injury_body_part",
        "injury_notes",
    )

    def get_players_raw(self, cache_ttl_hours: float = 24.0) -> dict[str, dict[str, Any]]:
        cache_path = (self.cache_dir / "sleeper_players.json") if self.cache_dir else None
        if cache_path and cache_path.exists():
            age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
            if age_hours < cache_ttl_hours:
                return json.loads(cache_path.read_text(encoding="utf-8"))
        raw = self._get_json("players/nba")
        if isinstance(raw, dict):
            data = {
                str(pid): {
                    k: v
                    for k, v in p.items()
                    if k in self._SLEEPER_PLAYER_FIELDS and v is not None
                }
                for pid, p in raw.items()
                if isinstance(p, dict)
            }
        else:
            data = {}
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(data), encoding="utf-8")
        return data

    def get_players(self, cache_ttl_hours: float = 24.0) -> dict[str, PlayerInfo]:
        raw = self.get_players_raw(cache_ttl_hours=cache_ttl_hours)
        out: dict[str, PlayerInfo] = {}
        for pid, p in raw.items():
            if not isinstance(p, dict):
                continue
            full_name = p.get("full_name") or f"{p.get('first_name', '')} {p.get('last_name', '')}".strip()
            if not full_name:
                continue
            fpos = tuple(p.get("fantasy_positions") or ([p["position"]] if p.get("position") else ["UTIL"]))
            out[str(pid)] = PlayerInfo(
                player_id=str(pid),
                full_name=full_name,
                player_key=normalize_name(full_name),
                team=normalize_team(p.get("team")),
                fantasy_positions=fpos,
                injury_status=p.get("injury_status"),
                status=p.get("status"),
                age=_opt_float(p.get("age")),
                birth_date=_opt_str(p.get("birth_date")),
                years_exp=_opt_int(p.get("years_exp")),
                height_in=_opt_float(p.get("height")),
                weight_lb=_opt_float(p.get("weight")),
                injury_body_part=_opt_str(p.get("injury_body_part")),
                injury_notes=_opt_str(p.get("injury_notes")),
            )
        return out

    def get_league_snapshot(
        self,
        league_id: str,
        week: int | None = None,
        cache_ttl_hours: float = 24.0,
    ) -> LeagueSnapshot:
        state = self.get_nba_state()
        league = self.get_league(league_id)
        users = self.get_users(league_id)
        rosters = self.get_rosters(league_id)
        live_week = int(state.get("week") or league.get("settings", {}).get("leg") or 1)
        active_week = int(week or live_week)
        matchups = self.get_matchups(league_id, active_week)
        players_db = self.get_players(cache_ttl_hours=cache_ttl_hours)

        user_map = {
            u["user_id"]: u.get("display_name") or u.get("username") or u["user_id"]
            for u in users
        }
        matchup_map = {int(m["roster_id"]): m for m in matchups if m.get("roster_id") is not None}

        scoring = dict(DEFAULT_SCORING)
        raw_scoring = league.get("scoring_settings") or {}
        for k, v in raw_scoring.items():
            if v is not None:
                scoring[k] = float(v)

        settings = league.get("settings") or {}
        teams: dict[int, TeamState] = {}
        rostered_ids: set[str] = set()

        for r in rosters:
            rid = int(r["roster_id"])
            owner_id = str(r.get("owner_id") or "")
            rs = r.get("settings") or {}
            m = matchup_map.get(rid, {})
            players = [str(p) for p in (r.get("players") or [])]
            starters = [str(p) for p in (m.get("starters") or r.get("starters") or [])]
            reserve = [str(p) for p in (r.get("reserve") or [])]
            rostered_ids.update(players)

            fpts_val = float(rs.get("fpts", 0) or 0) + float(rs.get("fpts_decimal", 0) or 0) / 100.0
            fpts_ag = float(rs.get("fpts_against", 0) or 0) + float(rs.get("fpts_against_decimal", 0) or 0) / 100.0

            teams[rid] = TeamState(
                roster_id=rid,
                owner_id=owner_id,
                display_name=user_map.get(owner_id, f"Team {rid}"),
                wins=int(rs.get("wins", 0) or 0),
                losses=int(rs.get("losses", 0) or 0),
                ties=int(rs.get("ties", 0) or 0),
                fpts=fpts_val,
                fpts_against=fpts_ag,
                players=players,
                starters=starters,
                reserve=reserve,
                players_points={str(k): float(v) for k, v in (m.get("players_points") or {}).items()},
                matchup_id=int(m["matchup_id"]) if m.get("matchup_id") is not None else None,
                points=float(m.get("points", 0.0) or 0.0),
            )

        free_agent_ids = [
            pid
            for pid, info in players_db.items()
            if pid not in rostered_ids and info.team and info.status == "ACT"
        ]

        injured_out_keys_by_team: dict[str, set[str]] = {}
        for info in players_db.values():
            if info.team and info.injury_status in {"Out", "IR", "OFS", "SUS"}:
                injured_out_keys_by_team.setdefault(info.team, set()).add(info.player_key)

        added_at_by_roster: dict[int, dict[str, int]] = {}
        try:
            transactions = self.get_transactions(league_id, active_week) or []
        except Exception:
            transactions = []
        for tx in transactions:
            if not isinstance(tx, dict):
                continue
            if tx.get("status") != "complete" or tx.get("type") not in {"free_agent", "waiver"}:
                continue
            adds = tx.get("adds")
            if not isinstance(adds, dict):
                continue
            ts_ms = int(tx.get("status_updated") or tx.get("created") or 0)
            for pid_raw, rid_raw in adds.items():
                if rid_raw is None:
                    continue
                rid_int = int(rid_raw)
                pid_str = str(pid_raw)
                prev_ts = added_at_by_roster.get(rid_int, {}).get(pid_str, 0)
                if ts_ms >= prev_ts:
                    added_at_by_roster.setdefault(rid_int, {})[pid_str] = ts_ms

        season_str = str(league.get("season") or state.get("season") or "2026")
        try:
            week_player_games = self.get_week_player_stats(
                season_str, active_week, scoring=scoring
            )
        except Exception:
            week_player_games = {}

        return LeagueSnapshot(
            league_id=str(league_id),
            league_name=str(league.get("name") or f"League {league_id}"),
            season=season_str,
            week=active_week,
            season_start_date=str(state.get("season_start_date") or "2026-10-20"),
            playoff_week_start=int(settings.get("playoff_week_start", 22) or 22),
            playoff_teams=int(settings.get("playoff_teams", 6) or 6),
            num_teams=int(settings.get("num_teams", len(teams)) or len(teams)),
            roster_positions=list(league.get("roster_positions") or ["PG", "SG", "G", "SF", "PF", "F", "C", "UTIL", "UTIL"]),
            scoring_settings=scoring,
            teams=teams,
            players_db=players_db,
            rostered_ids=rostered_ids,
            free_agent_ids=free_agent_ids,
            injured_out_keys_by_team=injured_out_keys_by_team,
            added_at_by_roster=added_at_by_roster,
            live_week=live_week,
            week_player_games=week_player_games,
        )

    def get_league_weekly_history(
        self,
        league_id: str,
        max_seasons: int = 4,
        cache_ttl_hours: float = 2.0,
    ) -> list[dict[str, Any]]:
        """Fetch completed weekly matchup records across the league's multi-season chain."""
        records: list[dict[str, Any]] = []
        current_owner_names: dict[str, str] = {}
        cur_lid: str | None = str(league_id)
        visited: set[str] = set()

        for season_idx in range(max_seasons):
            if not cur_lid or cur_lid in visited:
                break
            visited.add(cur_lid)

            lg = self.get_league(cur_lid)
            status = str(lg.get("status") or "")
            cache_path = (
                self.cache_dir / f"history_season_{cur_lid}.json"
                if self.cache_dir
                else None
            )
            is_complete = status == "complete"
            if cache_path and cache_path.exists():
                age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
                if is_complete or age_hours < cache_ttl_hours:
                    cached_rows = json.loads(cache_path.read_text(encoding="utf-8"))
                    has_starters = bool(
                        cached_rows
                        and "starters" in cached_rows[0]
                        and "starters_points" in cached_rows[0]
                        and "h2h_source" in cached_rows[0]
                    )
                    if has_starters:
                        if season_idx == 0:
                            for row in cached_rows:
                                if row.get("owner_id") and row.get("manager"):
                                    current_owner_names[str(row["owner_id"])] = str(row["manager"])
                        records.extend(cached_rows)
                        cur_lid = str(lg.get("previous_league_id") or "") or None
                        continue

            season_str = str(lg.get("season") or "")
            settings = lg.get("settings") or {}
            po_start = int(settings.get("playoff_week_start", 22) or 22)
            users = self.get_users(cur_lid)
            rosters = self.get_rosters(cur_lid)

            user_map = {
                str(u["user_id"]): str(u.get("display_name") or u.get("username") or u["user_id"])
                for u in users
            }
            if season_idx == 0:
                current_owner_names.update(user_map)

            roster_owner: dict[int, tuple[str, str]] = {}
            roster_record_str: dict[int, str] = {}
            for r in rosters:
                rid = int(r["roster_id"])
                oid = str(r.get("owner_id") or f"r{rid}")
                name = current_owner_names.get(oid) or user_map.get(oid, f"Team {rid}")
                roster_owner[rid] = (oid, name)
                roster_record_str[rid] = str((r.get("metadata") or {}).get("record") or "").strip().upper()

            if status == "in_season":
                last_wk = int(settings.get("last_scored_leg") or max(0, int(settings.get("leg", 1) or 1) - 1))
            else:
                last_wk = int(settings.get("last_scored_leg") or (po_start + 2))

            season_rows: list[dict[str, Any]] = []
            if last_wk >= 1:
                weeks_to_fetch = list(range(1, last_wk + 1))
                week_matchups: dict[int, list[dict[str, Any]]] = {}
                with ThreadPoolExecutor(max_workers=8) as pool:
                    fut_map = {pool.submit(self.get_matchups, cur_lid, w): w for w in weeks_to_fetch}
                    for fut in as_completed(fut_map):
                        w = fut_map[fut]
                        try:
                            week_matchups[w] = fut.result()
                        except Exception:
                            week_matchups[w] = []

                for w in weeks_to_fetch:
                    ms = week_matchups.get(w, [])
                    if not ms:
                        continue
                    max_pts = max(float(m.get("points") or 0.0) for m in ms)
                    if max_pts <= 0.0:
                        continue

                    # Pair H2H opponents by matchup_id
                    by_mid: dict[int, list[dict[str, Any]]] = {}
                    for m in ms:
                        if m.get("matchup_id") is not None:
                            by_mid.setdefault(int(m["matchup_id"]), []).append(m)

                    for m in ms:
                        rid = int(m.get("roster_id") or 0)
                        if rid not in roster_owner:
                            continue
                        oid, mgr_name = roster_owner[rid]
                        pts = float(m.get("points") or 0.0)
                        sp = m.get("starters_points") or []
                        starters = m.get("starters") or []
                        pp_vals = sorted(
                            (float(v) for v in (m.get("players_points") or {}).values()),
                            reverse=True,
                        )
                        tot_slots = len(starters) if starters else 9
                        act_slots = sum(1 for x in sp if float(x or 0.0) != 0.0)
                        opt_pts = sum(pp_vals[:tot_slots]) if pp_vals else pts

                        mid = m.get("matchup_id")
                        opp_pts: float | None = None
                        h2h_win: float | None = None
                        h2h_source = "matchup_pts"
                        if mid is not None and len(by_mid.get(int(mid), [])) == 2:
                            opp_m = next(x for x in by_mid[int(mid)] if int(x["roster_id"]) != rid)
                            opp_pts = float(opp_m.get("points") or 0.0)
                            if pts > opp_pts + 1e-9:
                                h2h_win = 1.0
                            elif abs(pts - opp_pts) <= 1e-9:
                                h2h_win = 0.5
                            else:
                                h2h_win = 0.0

                        rec_str = roster_record_str.get(rid, "")
                        if w < po_start and 1 <= w <= len(rec_str) and rec_str[w - 1] in {"W", "L", "T"}:
                            ch = rec_str[w - 1]
                            h2h_win = 1.0 if ch == "W" else (0.0 if ch == "L" else 0.5)
                            h2h_source = "official_record"

                        season_rows.append(
                            {
                                "season": season_str,
                                "league_id": cur_lid,
                                "week": w,
                                "is_playoff": bool(w >= po_start),
                                "owner_id": oid,
                                "manager": mgr_name,
                                "roster_id": rid,
                                "matchup_id": int(mid) if mid is not None else None,
                                "points": round(pts, 2),
                                "opp_points": round(opp_pts, 2) if opp_pts is not None else None,
                                "h2h_win": h2h_win,
                                "h2h_source": h2h_source,
                                "active_slots": int(act_slots),
                                "total_slots": int(tot_slots),
                                "optimal_points": round(opt_pts, 2),
                                "starters": [str(p) for p in starters],
                                "starters_points": [float(x or 0.0) for x in sp],
                                "players": [str(p) for p in (m.get("players") or [])],
                            }
                        )

            if cache_path and season_rows:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(season_rows), encoding="utf-8")

            records.extend(season_rows)
            cur_lid = str(lg.get("previous_league_id") or "") or None

        return records
