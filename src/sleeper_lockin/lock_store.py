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

    @staticmethod
    def _clean_slot(slot: str | None) -> str | None:
        if not isinstance(slot, str):
            return None
        s = slot.strip().upper()
        if not s or s == "AUTO":
            return None
        return s

    @classmethod
    def _normalize_entry(cls, val: Any) -> tuple[bool | None, str | None]:
        if isinstance(val, bool):
            return (val, None)
        if isinstance(val, dict):
            locked_raw = val.get("locked")
            locked = bool(locked_raw) if locked_raw is not None else None
            slot = cls._clean_slot(val.get("slot"))
            return (locked, slot)
        return (None, None)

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

    def get_week_lock_entries(
        self, league_id: str, season: str | int, week: int
    ) -> dict[str, dict[str, dict[str, Any]]]:
        """Return `{roster_id_str: {player_id_str: {'locked': bool, 'slot': str | None}}}`."""
        wk_key = self._week_key(league_id, season, week)
        with self._lock:
            raw = self._read_raw()
            week_entry = raw.get(wk_key, {})
            if not isinstance(week_entry, dict):
                return {}
            out: dict[str, dict[str, dict[str, Any]]] = {}
            for rid, pmap in week_entry.items():
                if not isinstance(pmap, dict):
                    continue
                cleaned: dict[str, dict[str, Any]] = {}
                for pid, val in pmap.items():
                    locked, slot = self._normalize_entry(val)
                    if locked is True:
                        cleaned[str(pid)] = {"locked": True, "slot": slot}
                    elif locked is False:
                        cleaned[str(pid)] = {"locked": False, "slot": None}
                if cleaned:
                    out[str(rid)] = cleaned
            return out

    def get_roster_lock_entries(
        self, league_id: str, season: str | int, week: int, roster_id: int | str
    ) -> dict[str, dict[str, Any]]:
        """Return `{player_id: {'locked': bool, 'slot': str | None}}` for a single roster."""
        return dict(self.get_week_lock_entries(league_id, season, week).get(str(roster_id), {}))

    def get_week_locks(
        self, league_id: str, season: str | int, week: int
    ) -> dict[str, dict[str, bool]]:
        """Return mapping `{roster_id_str: {player_id_str: bool}}` for a league week."""
        entries = self.get_week_lock_entries(league_id, season, week)
        return {
            rid: {pid: bool(info["locked"]) for pid, info in pmap.items()}
            for rid, pmap in entries.items()
        }

    def get_roster_locks(
        self, league_id: str, season: str | int, week: int, roster_id: int | str
    ) -> dict[str, bool]:
        """Return `{player_id: bool}` saved locks for a single team roster."""
        week_locks = self.get_week_locks(league_id, season, week)
        return dict(week_locks.get(str(roster_id), {}))

    def get_roster_locked_slots(
        self, league_id: str, season: str | int, week: int, roster_id: int | str
    ) -> dict[str, str]:
        """Return `{player_id: slot}` for saved locked players with an explicit slot."""
        entries = self.get_roster_lock_entries(league_id, season, week, roster_id)
        return {
            pid: str(info["slot"])
            for pid, info in entries.items()
            if info.get("locked") and info.get("slot")
        }

    def set_player_lock(
        self,
        league_id: str,
        season: str | int,
        week: int,
        roster_id: int | str,
        player_id: str,
        locked: bool | None,
        slot: str | None = None,
    ) -> dict[str, dict[str, bool]]:
        """Persist or clear a player's lock state & optional slot, returning updated week locks."""
        wk_key = self._week_key(league_id, season, week)
        rid_key = str(roster_id)
        pid_key = str(player_id)
        slot_clean = self._clean_slot(slot)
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

            if locked is None:
                roster_entry.pop(pid_key, None)
            elif locked is False:
                roster_entry[pid_key] = False
            elif slot_clean:
                roster_entry[pid_key] = {"locked": True, "slot": slot_clean}
            else:
                roster_entry[pid_key] = True

            if not roster_entry:
                week_entry.pop(rid_key, None)
            if not week_entry:
                raw.pop(wk_key, None)

            self._write_raw(raw)
        return self.get_week_locks(league_id, season, week)

    def set_roster_locks_batch(
        self,
        league_id: str,
        season: str | int,
        week: int,
        roster_id: int | str,
        items: list[dict[str, Any]],
    ) -> dict[str, dict[str, bool]]:
        """Atomically persist multiple lock/slot updates for a roster in one disk write."""
        wk_key = self._week_key(league_id, season, week)
        rid_key = str(roster_id)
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

            for item in items:
                pid_key = str(item.get("player_id") or "").strip()
                if not pid_key:
                    continue
                locked = item.get("locked", True)
                slot_clean = self._clean_slot(item.get("slot"))
                if locked is None:
                    roster_entry.pop(pid_key, None)
                elif locked is False:
                    roster_entry[pid_key] = False
                elif slot_clean:
                    roster_entry[pid_key] = {"locked": True, "slot": slot_clean}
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
