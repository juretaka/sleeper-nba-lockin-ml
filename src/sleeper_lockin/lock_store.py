"""Persistent disk store for manual two-sided Lock-In states by league, season, week, and roster."""

from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any


class LockStateStore:
    """Thread-safe atomic JSON store persisting Lock-In toggles across reloads & sessions."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    @staticmethod
    def _week_key(league_id: str, season: str | int, week: int) -> str:
        return f"{str(league_id).strip()}:{str(season).strip()}:{int(week)}"

    def _read_raw(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            text = self.path.read_text(encoding="utf-8").strip()
            if not text:
                return {}
            data = json.loads(text)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_raw(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, self.path)

    def get_week_locks(
        self, league_id: str, season: str | int, week: int
    ) -> dict[str, dict[str, bool]]:
        """Return mapping `{roster_id_str: {player_id_str: bool}}` for a league week."""
        wk_key = self._week_key(league_id, season, week)
        with self._lock:
            raw = self._read_raw()
            week_entry = raw.get(wk_key, {})
            if not isinstance(week_entry, dict):
                return {}
            out: dict[str, dict[str, bool]] = {}
            for rid, pmap in week_entry.items():
                if isinstance(pmap, dict):
                    cleaned = {str(pid): bool(val) for pid, val in pmap.items() if isinstance(val, bool)}
                    if cleaned:
                        out[str(rid)] = cleaned
            return out

    def get_roster_locks(
        self, league_id: str, season: str | int, week: int, roster_id: int | str
    ) -> dict[str, bool]:
        """Return `{player_id: bool}` saved locks for a single team roster."""
        week_locks = self.get_week_locks(league_id, season, week)
        return dict(week_locks.get(str(roster_id), {}))

    def set_player_lock(
        self,
        league_id: str,
        season: str | int,
        week: int,
        roster_id: int | str,
        player_id: str,
        locked: bool | None,
    ) -> dict[str, dict[str, bool]]:
        """Persist or clear a single player's lock state and return updated week locks."""
        wk_key = self._week_key(league_id, season, week)
        rid_key = str(roster_id)
        pid_key = str(player_id)
        with self._lock:
            raw = self._read_raw()
            week_entry = raw.setdefault(wk_key, {})
            if not isinstance(week_entry, dict):
                week_entry = {}
                raw[wk_key] = week_entry
            roster_entry = week_entry.setdefault(rid_key, {})
            if not isinstance(roster_entry, dict):
                roster_entry = {}
                week_entry[rid_key] = roster_entry

            if locked is None or locked is False:
                roster_entry.pop(pid_key, None)
            else:
                roster_entry[pid_key] = True

            if not roster_entry:
                week_entry.pop(rid_key, None)
            if not week_entry:
                raw.pop(wk_key, None)

            self._write_raw(raw)
        return self.get_week_locks(league_id, season, week)

    def clear_roster_locks(
        self,
        league_id: str,
        season: str | int,
        week: int,
        roster_id: int | str | None = None,
    ) -> dict[str, dict[str, bool]]:
        """Clear saved locks for a single roster (or the entire week if `roster_id` is None)."""
        wk_key = self._week_key(league_id, season, week)
        with self._lock:
            raw = self._read_raw()
            if roster_id is None:
                raw.pop(wk_key, None)
            else:
                week_entry = raw.get(wk_key)
                if isinstance(week_entry, dict):
                    week_entry.pop(str(roster_id), None)
                    if not week_entry:
                        raw.pop(wk_key, None)
            self._write_raw(raw)
        return self.get_week_locks(league_id, season, week)
