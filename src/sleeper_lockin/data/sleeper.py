"""Sleeper NBA API client and league snapshot builder."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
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

    def get_league(self, league_id: str) -> dict[str, Any]:
        return self._get_json(f"league/{league_id}")

    def get_users(self, league_id: str) -> list[dict[str, Any]]:
        return self._get_json(f"league/{league_id}/users")

    def get_rosters(self, league_id: str) -> list[dict[str, Any]]:
        return self._get_json(f"league/{league_id}/rosters")

    def get_matchups(self, league_id: str, week: int) -> list[dict[str, Any]]:
        return self._get_json(f"league/{league_id}/matchups/{week}")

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

    def get_players_raw(self, cache_ttl_hours: float = 24.0) -> dict[str, dict[str, Any]]:
        cache_path = (self.cache_dir / "sleeper_players.json") if self.cache_dir else None
        if cache_path and cache_path.exists():
            age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
            if age_hours < cache_ttl_hours:
                return json.loads(cache_path.read_text(encoding="utf-8"))
        data = self._get_json("players/nba")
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
        active_week = int(week or state.get("week") or league.get("settings", {}).get("leg") or 1)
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

        return LeagueSnapshot(
            league_id=str(league_id),
            league_name=str(league.get("name") or f"League {league_id}"),
            season=str(league.get("season") or state.get("season") or "2026"),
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
        )
