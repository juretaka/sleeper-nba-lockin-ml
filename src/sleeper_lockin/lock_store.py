"""Persistent disk store for manual two-sided Lock-In states by league, season, week, and roster."""

from __future__ import annotations

import json
import math
import os
import re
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

    @staticmethod
    def _clean_score(score: Any) -> float | None:
        if score is None or isinstance(score, bool):
            return None
        try:
            v = float(score)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(v):
            return None
        return round(v, 2)

    @staticmethod
    def _clean_label(label: Any) -> str | None:
        if not isinstance(label, str):
            return None
        s = label.strip()
        return s or None

    @classmethod
    def _normalize_entry(cls, val: Any) -> tuple[bool | None, str | None, float | None, str | None]:
        if isinstance(val, bool):
            return (val, None, None, None)
        if isinstance(val, dict):
            locked_raw = val.get("locked")
            locked = bool(locked_raw) if locked_raw is not None else None
            slot = cls._clean_slot(val.get("slot"))
            score = cls._clean_score(val.get("score"))
            game_label = cls._clean_label(val.get("game_label"))
            return (locked, slot, score, game_label)
        return (None, None, None, None)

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
        """Return `{roster_id_str: {player_id_str: {'locked': bool, 'slot': str | None, 'score': float | None, 'game_label': str | None}}}`."""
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
                    locked, slot, score, game_label = self._normalize_entry(val)
                    if locked is True:
                        entry: dict[str, Any] = {"locked": True, "slot": slot}
                        if score is not None:
                            entry["score"] = score
                        if game_label is not None:
                            entry["game_label"] = game_label
                        cleaned[str(pid)] = entry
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

    def get_roster_locked_scores(
        self, league_id: str, season: str | int, week: int, roster_id: int | str
    ) -> dict[str, float]:
        """Return `{player_id: score}` for saved locked players with an explicit score override."""
        entries = self.get_roster_lock_entries(league_id, season, week, roster_id)
        return {
            pid: float(info["score"])
            for pid, info in entries.items()
            if info.get("locked") and info.get("score") is not None
        }

    def get_roster_locked_game_labels(
        self, league_id: str, season: str | int, week: int, roster_id: int | str
    ) -> dict[str, str]:
        """Return `{player_id: game_label}` for saved locked players with an explicit game label."""
        entries = self.get_roster_lock_entries(league_id, season, week, roster_id)
        return {
            pid: str(info["game_label"])
            for pid, info in entries.items()
            if info.get("locked") and info.get("game_label")
        }

    @classmethod
    def _encode_entry(
        cls,
        locked: bool | None,
        slot: str | None,
        score: float | None,
        game_label: str | None,
    ) -> Any:
        if locked is None:
            return None
        if locked is False:
            return False
        slot_clean = cls._clean_slot(slot)
        score_clean = cls._clean_score(score)
        label_clean = cls._clean_label(game_label)
        if slot_clean is None and score_clean is None and label_clean is None:
            return True
        obj: dict[str, Any] = {"locked": True}
        if slot_clean is not None:
            obj["slot"] = slot_clean
        if score_clean is not None:
            obj["score"] = score_clean
        if label_clean is not None:
            obj["game_label"] = label_clean
        return obj

    def set_player_lock(
        self,
        league_id: str,
        season: str | int,
        week: int,
        roster_id: int | str,
        player_id: str,
        locked: bool | None,
        slot: str | None = None,
        score: float | None = None,
        game_label: str | None = None,
    ) -> dict[str, dict[str, bool]]:
        """Persist or clear a player's lock state, optional slot, and optional game score/label."""
        wk_key = self._week_key(league_id, season, week)
        rid_key = str(roster_id)
        pid_key = str(player_id)
        encoded = self._encode_entry(locked, slot, score, game_label)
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

            if encoded is None:
                roster_entry.pop(pid_key, None)
            else:
                roster_entry[pid_key] = encoded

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
        """Atomically persist multiple lock/slot/score updates for a roster in one disk write."""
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
                encoded = self._encode_entry(
                    item.get("locked", True),
                    item.get("slot"),
                    item.get("score"),
                    item.get("game_label"),
                )
                if encoded is None:
                    roster_entry.pop(pid_key, None)
                else:
                    roster_entry[pid_key] = encoded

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


class FirestoreLockStateStore(LockStateStore):
    """Per-user Cloud Firestore lock store using flat `lock_weeks` docs with 15s cache.

    When `owner_uid` is `None` (unauthenticated visitor), reads return `{}` without
    querying Firestore and writes raise `PermissionError`.
    """

    COLLECTION = "lock_weeks"
    MAX_CACHE_ENTRIES = 128
    MAX_ROSTERS_PER_WEEK = 64
    MAX_PLAYERS_PER_ROSTER = 50
    MAX_DOC_JSON_BYTES = 65536
    _LEAGUE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
    _SEASON_RE = re.compile(r"^[0-9]{4}(?:-[0-9]{2,4})?$")

    def __init__(
        self,
        project_id: str,
        database_id: str | None = None,
        owner_uid: str | None = None,
        client: Any = None,
        cache_ttl_sec: float = 15.0,
        shared_cache: dict[tuple[str, str, str, int], tuple[float, dict[str, dict[str, dict[str, Any]]]]] | None = None,
        shared_lock: threading.Lock | None = None,
    ) -> None:
        self.project_id = str(project_id)
        self.database_id = str(database_id).strip() if database_id else None
        self.owner_uid = str(owner_uid).strip() if owner_uid else None
        self._client = client
        self.cache_ttl_sec = float(cache_ttl_sec)
        self._cache = shared_cache if shared_cache is not None else {}
        self._lock = shared_lock if shared_lock is not None else threading.Lock()
        self.path = Path("<firestore>")

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from google.cloud import firestore

        db_arg = self.database_id or "(default)"
        self._client = firestore.Client(project=self.project_id, database=db_arg)
        return self._client

    @classmethod
    def _doc_id(cls, owner_uid: str, league_id: str, season: str | int, week: int) -> str:
        uid = str(owner_uid or "").strip()
        if not uid or len(uid) > 128 or "/" in uid or "__" in uid:
            raise ValueError("Invalid owner_uid for lock document ID.")
        lid = str(league_id or "").strip()
        if not lid or len(lid) > 64 or "__" in lid or not cls._LEAGUE_ID_RE.match(lid):
            raise ValueError("Invalid league_id for lock document ID.")
        sea = str(season or "").strip()
        if not sea or len(sea) > 16 or not cls._SEASON_RE.match(sea):
            raise ValueError("Invalid season for lock document ID.")
        wk = int(week)
        if wk < 1 or wk > 30:
            raise ValueError("Invalid week for lock document ID.")
        return f"{uid}__{lid}_{sea}_{wk}"

    def _cache_key(self, league_id: str, season: str | int, week: int) -> tuple[str, str, str, int]:
        return (str(self.owner_uid or ""), str(league_id).strip(), str(season).strip(), int(week))

    @staticmethod
    def _server_timestamp() -> Any:
        try:
            from google.cloud import firestore as gcf

            return gcf.SERVER_TIMESTAMP
        except Exception:
            from datetime import datetime, timezone

            return datetime.now(timezone.utc).isoformat()

    @classmethod
    def _normalize_week_map(cls, week_entry: Any) -> dict[str, dict[str, dict[str, Any]]]:
        if not isinstance(week_entry, dict):
            return {}
        out: dict[str, dict[str, dict[str, Any]]] = {}
        for rid, pmap in week_entry.items():
            if not isinstance(pmap, dict):
                continue
            cleaned: dict[str, dict[str, Any]] = {}
            for pid, val in pmap.items():
                locked, slot, score, game_label = cls._normalize_entry(val)
                if locked is True:
                    entry: dict[str, Any] = {"locked": True, "slot": slot}
                    if score is not None:
                        entry["score"] = score
                    if game_label is not None:
                        entry["game_label"] = game_label
                    cleaned[str(pid)] = entry
                elif locked is False:
                    cleaned[str(pid)] = {"locked": False, "slot": None}
            if cleaned:
                out[str(rid)] = cleaned
        return out

    def _require_owner(self) -> str:
        if not self.owner_uid:
            raise PermissionError("Sign in with Google to save locks.")
        return self.owner_uid

    def _read_week_raw(self, owner_uid: str, league_id: str, season: str | int, week: int) -> dict[str, Any]:
        doc_id = self._doc_id(owner_uid, league_id, season, week)
        snap = self._get_client().collection(self.COLLECTION).document(doc_id).get()
        if not snap.exists:
            return {}
        data = snap.to_dict() or {}
        if not isinstance(data, dict) or data.get("ownerId") != owner_uid:
            return {}
        raw_map = data.get("locksByRoster")
        return dict(raw_map) if isinstance(raw_map, dict) else {}

    def _write_week_raw(
        self,
        owner_uid: str,
        league_id: str,
        season: str | int,
        week: int,
        week_entry: dict[str, Any],
    ) -> None:
        if week_entry:
            if len(week_entry) > self.MAX_ROSTERS_PER_WEEK:
                raise ValueError(f"Too many rosters in lock document (max {self.MAX_ROSTERS_PER_WEEK}).")
            for pmap in week_entry.values():
                if isinstance(pmap, dict) and len(pmap) > self.MAX_PLAYERS_PER_ROSTER:
                    raise ValueError(f"Too many locked players on roster (max {self.MAX_PLAYERS_PER_ROSTER}).")
            encoded_bytes = len(json.dumps(week_entry, separators=(",", ":")).encode("utf-8"))
            if encoded_bytes > self.MAX_DOC_JSON_BYTES:
                raise ValueError(f"Lock document payload exceeds {self.MAX_DOC_JSON_BYTES} bytes.")
        doc_id = self._doc_id(owner_uid, league_id, season, week)
        doc_ref = self._get_client().collection(self.COLLECTION).document(doc_id)
        existing = doc_ref.get()
        if existing.exists:
            edata = existing.to_dict() or {}
            if isinstance(edata, dict) and edata.get("ownerId") != owner_uid:
                raise PermissionError("Cannot modify lock document owned by another user.")
        if not week_entry:
            doc_ref.delete()
        else:
            doc_ref.set(
                {
                    "ownerId": owner_uid,
                    "leagueId": str(league_id).strip(),
                    "season": str(season).strip(),
                    "week": int(week),
                    "locksByRoster": week_entry,
                    "updatedAt": self._server_timestamp(),
                }
            )
        self._cache.pop(self._cache_key(league_id, season, week), None)

    def get_week_lock_entries(
        self, league_id: str, season: str | int, week: int
    ) -> dict[str, dict[str, dict[str, Any]]]:
        """Return normalized lock entries scoped strictly to `self.owner_uid`."""
        if not self.owner_uid:
            return {}
        import time

        ckey = self._cache_key(league_id, season, week)
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(ckey)
            if hit is not None and (now - hit[0]) < self.cache_ttl_sec:
                return json.loads(json.dumps(hit[1]))
            raw_map = self._read_week_raw(self.owner_uid, league_id, season, week)
            norm = self._normalize_week_map(raw_map)
            now_write = time.monotonic()
            expired_keys = [k for k, (ts, _val) in self._cache.items() if (now_write - ts) >= self.cache_ttl_sec]
            for ek in expired_keys:
                self._cache.pop(ek, None)
            while len(self._cache) >= self.MAX_CACHE_ENTRIES:
                oldest_key = min(self._cache.items(), key=lambda item: item[1][0])[0]
                self._cache.pop(oldest_key, None)
            self._cache[ckey] = (now_write, norm)
            return json.loads(json.dumps(norm))

    def set_player_lock(
        self,
        league_id: str,
        season: str | int,
        week: int,
        roster_id: int | str,
        player_id: str,
        locked: bool | None,
        slot: str | None = None,
        score: float | None = None,
        game_label: str | None = None,
    ) -> dict[str, dict[str, bool]]:
        owner_uid = self._require_owner()
        rid_key = str(roster_id)
        pid_key = str(player_id or "").strip()
        if not pid_key:
            raise ValueError("player_id cannot be blank.")
        encoded = self._encode_entry(locked, slot, score, game_label)
        with self._lock:
            week_entry = self._read_week_raw(owner_uid, league_id, season, week)
            roster_entry = week_entry.setdefault(rid_key, {})
            if not isinstance(roster_entry, dict):
                roster_entry = {}
                week_entry[rid_key] = roster_entry
            if encoded is None:
                roster_entry.pop(pid_key, None)
            else:
                roster_entry[pid_key] = encoded
            if not roster_entry:
                week_entry.pop(rid_key, None)
            self._write_week_raw(owner_uid, league_id, season, week, week_entry)
        return self.get_week_locks(league_id, season, week)

    def set_roster_locks_batch(
        self,
        league_id: str,
        season: str | int,
        week: int,
        roster_id: int | str,
        items: list[dict[str, Any]],
    ) -> dict[str, dict[str, bool]]:
        owner_uid = self._require_owner()
        rid_key = str(roster_id)
        with self._lock:
            week_entry = self._read_week_raw(owner_uid, league_id, season, week)
            roster_entry = week_entry.setdefault(rid_key, {})
            if not isinstance(roster_entry, dict):
                roster_entry = {}
                week_entry[rid_key] = roster_entry
            for item in items:
                pid_key = str(item.get("player_id") or "").strip()
                if not pid_key:
                    continue
                encoded = self._encode_entry(
                    item.get("locked", True),
                    item.get("slot"),
                    item.get("score"),
                    item.get("game_label"),
                )
                if encoded is None:
                    roster_entry.pop(pid_key, None)
                else:
                    roster_entry[pid_key] = encoded
            if not roster_entry:
                week_entry.pop(rid_key, None)
            self._write_week_raw(owner_uid, league_id, season, week, week_entry)
        return self.get_week_locks(league_id, season, week)

    def clear_roster_locks(
        self,
        league_id: str,
        season: str | int,
        week: int,
        roster_id: int | str | None = None,
    ) -> dict[str, dict[str, bool]]:
        owner_uid = self._require_owner()
        with self._lock:
            if roster_id is None:
                week_entry: dict[str, Any] = {}
            else:
                week_entry = self._read_week_raw(owner_uid, league_id, season, week)
                week_entry.pop(str(roster_id), None)
            self._write_week_raw(owner_uid, league_id, season, week, week_entry)
        return self.get_week_locks(league_id, season, week)

