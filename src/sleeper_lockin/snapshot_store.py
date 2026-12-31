"""Headless daily matchup Win% snapshot store & precomputed SWR warm cache.

Zero web-framework imports (fastapi/uvicorn/starlette/streamlit) so core ML/DP
modules and GitHub Actions workflows can use this module directly.
"""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

SNAPSHOT_KIND_PRIORITY: dict[str, int] = {
    "eod_frozen": 3,
    "start_frozen": 3,
    "backfill_frozen": 1,
}

_LEAGUE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_SEASON_RE = re.compile(r"^[0-9]{4}(?:-[0-9]{2,4})?$")
_MAX_WARM_CACHE_ENTRIES = 24
_MAX_FIRESTORE_CACHE_BYTES = 750_000


def canonical_pair_key(roster_a: int, roster_b: int) -> tuple[str, int, int, bool]:
    """Return `(pair_key, team_lo_id, team_hi_id, flipped)` in canonical order."""
    ra = int(roster_a)
    rb = int(roster_b)
    if ra <= rb:
        return f"{ra}_vs_{rb}", ra, rb, False
    return f"{rb}_vs_{ra}", rb, ra, True


def _invert_prob(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return round(1.0 - float(val), 4)
    except (TypeError, ValueError):
        return None


def _neg_num(val: Any, ndigits: int | None = None) -> float | None:
    if val is None:
        return None
    try:
        v = -float(val)
        return round(v, ndigits) if ndigits is not None else v
    except (TypeError, ValueError):
        return None


def _orient_event(ev: Any, flipped: bool) -> Any:
    if not isinstance(ev, Mapping):
        return copy.deepcopy(ev)
    out = copy.deepcopy(dict(ev))
    if not flipped:
        return out
    if "sign" in out and out["sign"] is not None:
        out["sign"] = -float(out["sign"])
    if "win_pct_delta" in out and out["win_pct_delta"] is not None:
        out["win_pct_delta"] = round(-float(out["win_pct_delta"]), 2)
    return out


def orient_snapshot_point(point: Mapping[str, Any], flipped: bool) -> dict[str, Any]:
    """Return a deep copy of a snapshot point oriented to the caller's (A, B) perspective."""
    out = copy.deepcopy(dict(point))
    if not flipped:
        return out

    if out.get("win_prob") is not None:
        out["win_prob"] = _invert_prob(out["win_prob"])

    if "win_prob_low" in out or "win_prob_high" in out:
        lo = out.get("win_prob_low")
        hi = out.get("win_prob_high")
        out["win_prob_low"] = _invert_prob(hi)
        out["win_prob_high"] = _invert_prob(lo)

    if any(k in out for k in ("win_prob_p10", "win_prob_p25", "win_prob_p75", "win_prob_p90")):
        p10 = out.get("win_prob_p10")
        p25 = out.get("win_prob_p25")
        p75 = out.get("win_prob_p75")
        p90 = out.get("win_prob_p90")
        out["win_prob_p10"] = _invert_prob(p90)
        out["win_prob_p25"] = _invert_prob(p75)
        out["win_prob_p75"] = _invert_prob(p25)
        out["win_prob_p90"] = _invert_prob(p10)

    if "proj_a" in out or "proj_b" in out:
        pa = out.get("proj_a")
        pb = out.get("proj_b")
        out["proj_a"] = pb
        out["proj_b"] = pa

    if "proj_margin" in out and out["proj_margin"] is not None:
        out["proj_margin"] = _neg_num(out["proj_margin"], 1)

    if "day_pts_a" in out or "day_pts_b" in out:
        da = out.get("day_pts_a")
        db = out.get("day_pts_b")
        out["day_pts_a"] = db
        out["day_pts_b"] = da

    if "day_delta_pct" in out and out["day_delta_pct"] is not None:
        out["day_delta_pct"] = _neg_num(out["day_delta_pct"], 1)

    if isinstance(out.get("contributors"), list):
        out["contributors"] = [_orient_event(e, True) for e in out["contributors"]]

    if isinstance(out.get("highlight"), Mapping):
        out["highlight"] = _orient_event(out["highlight"], True)

    if isinstance(out.get("other_players"), Mapping):
        op = copy.deepcopy(dict(out["other_players"]))
        if op.get("win_pct_delta") is not None:
            op["win_pct_delta"] = round(-float(op["win_pct_delta"]), 1)
        out["other_players"] = op

    return out


def _snapshot_priority(entry: Mapping[str, Any] | None) -> int:
    if not isinstance(entry, Mapping):
        return 0
    return SNAPSHOT_KIND_PRIORITY.get(str(entry.get("snapshot_kind") or ""), 0)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, path)


def _json_safe_copy(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


class DailySnapshotStore:
    """Atomic local JSON store for immutable daily matchup Win% trajectory snapshots."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._mtime: float | None = None
        self._data: dict[str, Any] = {}

    @staticmethod
    def _week_key(league_id: str, season: str | int, week: int) -> str:
        return f"{str(league_id).strip()}_{str(season).strip()}_{int(week)}"

    def _read_raw(self) -> dict[str, Any]:
        with self._lock:
            if not self.path.exists():
                self._mtime = None
                self._data = {}
                return {}
            try:
                mtime = self.path.stat().st_mtime
            except OSError:
                return copy.deepcopy(self._data)
            if self._mtime is not None and mtime == self._mtime:
                return copy.deepcopy(self._data)
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raw = {}
            except Exception:
                raw = {}
            self._mtime = mtime
            self._data = raw
            return copy.deepcopy(raw)

    def _write_raw(self, raw: dict[str, Any]) -> None:
        with self._lock:
            _atomic_write_json(self.path, raw)
            try:
                self._mtime = self.path.stat().st_mtime
            except OSError:
                self._mtime = None
            self._data = copy.deepcopy(raw)

    def get_matchup_snapshots(
        self,
        league_id: str,
        season: str | int,
        week: int,
        roster_a: int,
        roster_b: int,
    ) -> dict[str, dict[str, Any]]:
        """Return `{day_key: oriented_point}` for `(roster_a, roster_b)`."""
        wk_key = self._week_key(league_id, season, week)
        pair_key, _, _, flipped = canonical_pair_key(roster_a, roster_b)
        raw = self._read_raw()
        wk_map = raw.get(wk_key)
        if not isinstance(wk_map, dict):
            return {}
        pair_map = wk_map.get(pair_key)
        if not isinstance(pair_map, dict):
            return {}
        days = pair_map.get("days")
        if not isinstance(days, dict):
            return {}
        return {
            str(d_key): orient_snapshot_point(val, flipped)
            for d_key, val in days.items()
            if isinstance(val, Mapping)
        }

    def record_day_snapshot(
        self,
        league_id: str,
        season: str | int,
        week: int,
        roster_a: int,
        roster_b: int,
        day_key: str,
        point_payload: Mapping[str, Any],
        *,
        force: bool = False,
    ) -> bool:
        """Persist a single day snapshot in canonical orientation unless frozen with >= priority."""
        changed = self.record_week_snapshots_batch(
            league_id,
            season,
            week,
            [
                {
                    "roster_a": roster_a,
                    "roster_b": roster_b,
                    "day_key": day_key,
                    "point_payload": dict(point_payload),
                }
            ],
            force=force,
        )
        return changed > 0

    def _merge_entries_into_week_map(
        self,
        wk_map: dict[str, Any],
        entries: list[dict[str, Any]],
        *,
        force: bool = False,
    ) -> int:
        changed = 0
        for item in entries:
            ra = int(item["roster_a"])
            rb = int(item["roster_b"])
            d_key = str(item["day_key"]).strip()
            payload = item.get("point_payload")
            if not d_key or not isinstance(payload, Mapping):
                continue
            pair_key, lo, hi, flipped = canonical_pair_key(ra, rb)
            canonical_pt = _json_safe_copy(orient_snapshot_point(payload, flipped))
            canonical_pt["key"] = d_key
            canonical_pt["is_snapshot"] = True

            pair_entry = wk_map.get(pair_key)
            if not isinstance(pair_entry, dict):
                pair_entry = {"team_lo_id": lo, "team_hi_id": hi, "days": {}}
                wk_map[pair_key] = pair_entry
            days = pair_entry.get("days")
            if not isinstance(days, dict):
                days = {}
                pair_entry["days"] = days

            existing = days.get(d_key)
            if isinstance(existing, Mapping) and not force:
                if _snapshot_priority(existing) >= _snapshot_priority(canonical_pt):
                    continue
            days[d_key] = canonical_pt
            changed += 1
        return changed

    def record_week_snapshots_batch(
        self,
        league_id: str,
        season: str | int,
        week: int,
        entries: list[dict[str, Any]],
        *,
        force: bool = False,
    ) -> int:
        """Atomically persist multiple snapshot entries for one league week."""
        if not entries:
            return 0
        wk_key = self._week_key(league_id, season, week)
        with self._lock:
            raw = self._read_raw()
            wk_map = raw.get(wk_key)
            if not isinstance(wk_map, dict):
                wk_map = {}
                raw[wk_key] = wk_map
            changed = self._merge_entries_into_week_map(wk_map, entries, force=force)
            if changed > 0:
                self._write_raw(raw)
            return changed


def _merge_week_maps(seed_wk: Mapping[str, Any], remote_wk: Mapping[str, Any]) -> dict[str, Any]:
    """Merge local seed week map with remote Firestore week map (higher priority wins; remote wins ties)."""
    merged: dict[str, Any] = {}
    all_pairs = set(seed_wk.keys()) | set(remote_wk.keys())
    for pk in all_pairs:
        s_pair = seed_wk.get(pk) if isinstance(seed_wk.get(pk), Mapping) else {}
        r_pair = remote_wk.get(pk) if isinstance(remote_wk.get(pk), Mapping) else {}
        lo = r_pair.get("team_lo_id", s_pair.get("team_lo_id"))
        hi = r_pair.get("team_hi_id", s_pair.get("team_hi_id"))
        s_days = s_pair.get("days") if isinstance(s_pair.get("days"), Mapping) else {}
        r_days = r_pair.get("days") if isinstance(r_pair.get("days"), Mapping) else {}
        days_out: dict[str, Any] = {}
        for dk in set(s_days.keys()) | set(r_days.keys()):
            sv = s_days.get(dk) if isinstance(s_days.get(dk), Mapping) else None
            rv = r_days.get(dk) if isinstance(r_days.get(dk), Mapping) else None
            if sv is not None and rv is not None:
                days_out[str(dk)] = copy.deepcopy(dict(rv)) if _snapshot_priority(rv) >= _snapshot_priority(sv) else copy.deepcopy(dict(sv))
            elif rv is not None:
                days_out[str(dk)] = copy.deepcopy(dict(rv))
            elif sv is not None:
                days_out[str(dk)] = copy.deepcopy(dict(sv))
        if days_out:
            merged[str(pk)] = {"team_lo_id": lo, "team_hi_id": hi, "days": days_out}
    return merged


class FirestoreDailySnapshotStore(DailySnapshotStore):
    """Firestore-backed shared snapshot store merged with an optional local seed file."""

    COLLECTION = "daily_matchup_snapshots"

    def __init__(
        self,
        project_id: str,
        database_id: str | None = None,
        seed_path: Path | None = None,
        client: Any = None,
        cache_ttl_sec: float = 60.0,
    ) -> None:
        self.project_id = str(project_id)
        self.database_id = str(database_id).strip() if database_id else None
        self.seed_path = Path(seed_path) if seed_path is not None else None
        self._client = client
        self.cache_ttl_sec = float(cache_ttl_sec)
        self._lock = threading.RLock()
        self._week_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._seed_store = DailySnapshotStore(self.seed_path) if self.seed_path is not None else None
        self.path = self.seed_path or Path("<firestore-snapshots>")

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from google.cloud import firestore

        db_arg = self.database_id or "(default)"
        self._client = firestore.Client(project=self.project_id, database=db_arg)
        return self._client

    @classmethod
    def _doc_id(cls, league_id: str, season: str | int, week: int) -> str:
        lid = str(league_id or "").strip()
        if not lid or len(lid) > 64 or not _LEAGUE_ID_RE.match(lid):
            raise ValueError("Invalid league_id for snapshot document ID.")
        sea = str(season or "").strip()
        if not sea or len(sea) > 16 or not _SEASON_RE.match(sea):
            raise ValueError("Invalid season for snapshot document ID.")
        wk = int(week)
        if wk < 1 or wk > 30:
            raise ValueError("Invalid week for snapshot document ID.")
        return f"{lid}_{sea}_{wk}"

    def _load_week_merged(self, league_id: str, season: str | int, week: int, *, bypass_cache: bool = False) -> dict[str, Any]:
        wk_key = self._doc_id(league_id, season, week)
        now = time.monotonic()
        with self._lock:
            if not bypass_cache:
                hit = self._week_cache.get(wk_key)
                if hit is not None and (now - hit[0]) < self.cache_ttl_sec:
                    return copy.deepcopy(hit[1])

            seed_wk: dict[str, Any] = {}
            if self._seed_store is not None:
                seed_raw = self._seed_store._read_raw()
                if isinstance(seed_raw.get(wk_key), dict):
                    seed_wk = seed_raw[wk_key]

            remote_wk: dict[str, Any] = {}
            try:
                snap = self._get_client().collection(self.COLLECTION).document(wk_key).get()
                if snap.exists:
                    data = snap.to_dict() or {}
                    pairs = data.get("pairs")
                    if isinstance(pairs, dict):
                        remote_wk = pairs
            except Exception:
                remote_wk = {}

            merged = _merge_week_maps(seed_wk, remote_wk)
            self._week_cache[wk_key] = (time.monotonic(), copy.deepcopy(merged))
            return merged

    def get_matchup_snapshots(
        self,
        league_id: str,
        season: str | int,
        week: int,
        roster_a: int,
        roster_b: int,
    ) -> dict[str, dict[str, Any]]:
        try:
            wk_map = self._load_week_merged(league_id, season, week)
        except Exception:
            return {}
        pair_key, _, _, flipped = canonical_pair_key(roster_a, roster_b)
        pair_map = wk_map.get(pair_key)
        if not isinstance(pair_map, dict):
            return {}
        days = pair_map.get("days")
        if not isinstance(days, dict):
            return {}
        return {
            str(d_key): orient_snapshot_point(val, flipped)
            for d_key, val in days.items()
            if isinstance(val, Mapping)
        }

    def record_week_snapshots_batch(
        self,
        league_id: str,
        season: str | int,
        week: int,
        entries: list[dict[str, Any]],
        *,
        force: bool = False,
    ) -> int:
        if not entries:
            return 0
        try:
            wk_key = self._doc_id(league_id, season, week)
        except Exception:
            return 0
        with self._lock:
            wk_map = self._load_week_merged(league_id, season, week, bypass_cache=True)
            changed = self._merge_entries_into_week_map(wk_map, entries, force=force)
            if changed <= 0:
                return 0
            self._week_cache[wk_key] = (time.monotonic(), copy.deepcopy(wk_map))
            try:
                encoded_bytes = len(json.dumps(wk_map, separators=(",", ":")).encode("utf-8"))
                if encoded_bytes <= _MAX_FIRESTORE_CACHE_BYTES:
                    self._get_client().collection(self.COLLECTION).document(wk_key).set(
                        {
                            "leagueId": str(league_id).strip(),
                            "season": str(season).strip(),
                            "week": int(week),
                            "pairs": wk_map,
                            "updatedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                    )
            except Exception:
                pass
            return changed


def capture_trajectory_snapshots(
    store: DailySnapshotStore,
    league_id: str,
    season: str | int,
    week: int,
    roster_a: int,
    roster_b: int,
    traj: Mapping[str, Any] | None,
    week_schedule_df: pd.DataFrame | None = None,
    *,
    now_et: pd.Timestamp | None = None,
    force: bool = False,
) -> int:
    """Persist immutable Start and completed-day Win% trajectory snapshots."""
    if not store or not isinstance(traj, Mapping):
        return 0
    pts = traj.get("points")
    if not isinstance(pts, list) or not pts:
        return 0

    ts_et = now_et if now_et is not None else pd.Timestamp.now(tz="America/New_York")
    if getattr(ts_et, "tzinfo", None) is None:
        ts_et = ts_et.tz_localize("America/New_York")
    else:
        ts_et = ts_et.tz_convert("America/New_York")

    today_et = ts_et.strftime("%Y-%m-%d")
    cutoff_final_date = (ts_et - pd.Timedelta(hours=3)).strftime("%Y-%m-%d")
    recorded_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    start_pt = next((p for p in pts if isinstance(p, Mapping) and p.get("key") == "start"), None)
    now_pt = next((p for p in pts if isinstance(p, Mapping) and p.get("key") == "now"), None)
    past_pts = [p for p in pts if isinstance(p, Mapping) and p.get("phase") == "past" and p.get("key")]
    past_keys = {str(p.get("key")) for p in past_pts}

    def _base_point(src: Mapping[str, Any], *, snapshot_kind: str, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
        wp = src.get("win_prob")
        rec: dict[str, Any] = {
            "key": str(src.get("key") or ""),
            "label": str(src.get("label") or ""),
            "phase": str(src.get("phase") or "past"),
            "win_prob": round(float(wp), 4) if wp is not None else None,
            "win_prob_p10": round(float(wp), 4) if wp is not None else None,
            "win_prob_p25": round(float(wp), 4) if wp is not None else None,
            "win_prob_p75": round(float(wp), 4) if wp is not None else None,
            "win_prob_p90": round(float(wp), 4) if wp is not None else None,
            "day_delta_pct": round(float(src.get("day_delta_pct") or 0.0), 1),
            "remaining_sd": round(float(src.get("remaining_sd") or 0.0), 1),
            "proj_a": round(float(src.get("proj_a") or 0.0), 1),
            "proj_b": round(float(src.get("proj_b") or 0.0), 1),
            "proj_margin": round(float(src.get("proj_margin") or 0.0), 1),
            "day_pts_a": round(float(src.get("day_pts_a") or 0.0), 1),
            "day_pts_b": round(float(src.get("day_pts_b") or 0.0), 1),
            "contributors": copy.deepcopy(list(src.get("contributors") or [])),
            "all_contributors_count": int(src.get("all_contributors_count", len(src.get("contributors") or []))),
            "other_players": copy.deepcopy(src.get("other_players")),
            "highlight": copy.deepcopy(src.get("highlight")),
            "is_snapshot": True,
            "snapshot_kind": snapshot_kind,
            "recorded_at_utc": recorded_at_utc,
        }
        if overrides:
            rec.update(overrides)
        return rec

    entries: list[dict[str, Any]] = []

    if start_pt is not None and start_pt.get("win_prob") is not None:
        if not past_pts:
            entries.append(
                {
                    "roster_a": roster_a,
                    "roster_b": roster_b,
                    "day_key": "start",
                    "point_payload": _base_point(start_pt, snapshot_kind="start_frozen"),
                }
            )
        elif not start_pt.get("is_snapshot"):
            entries.append(
                {
                    "roster_a": roster_a,
                    "roster_b": roster_b,
                    "day_key": "start",
                    "point_payload": _base_point(start_pt, snapshot_kind="backfill_frozen"),
                }
            )

    # If the latest completed day finished prior to today (and past 3 AM ET cutoff), capture true EOD state from now_pt
    eod_key: str | None = None
    if past_pts and now_pt is not None and now_pt.get("win_prob") is not None:
        last_past = past_pts[-1]
        lp_key = str(last_past.get("key"))
        if lp_key <= cutoff_final_date and today_et not in past_keys:
            eod_key = lp_key
            wp_now = round(float(now_pt["win_prob"]), 4)
            entries.append(
                {
                    "roster_a": roster_a,
                    "roster_b": roster_b,
                    "day_key": lp_key,
                    "point_payload": _base_point(
                        last_past,
                        snapshot_kind="eod_frozen",
                        overrides={
                            "win_prob": wp_now,
                            "win_prob_p10": wp_now,
                            "win_prob_p25": wp_now,
                            "win_prob_p75": wp_now,
                            "win_prob_p90": wp_now,
                            "remaining_sd": round(float(now_pt.get("remaining_sd") or 0.0), 1),
                            "proj_a": round(float(now_pt.get("proj_a") or 0.0), 1),
                            "proj_b": round(float(now_pt.get("proj_b") or 0.0), 1),
                            "proj_margin": round(float(now_pt.get("proj_margin") or 0.0), 1),
                        },
                    ),
                }
            )

    # Freeze any other completed past day not yet captured (will never overwrite eod_frozen)
    for p in past_pts:
        p_key = str(p.get("key"))
        if p_key == eod_key:
            continue
        if p_key <= cutoff_final_date and p.get("win_prob") is not None:
            entries.append(
                {
                    "roster_a": roster_a,
                    "roster_b": roster_b,
                    "day_key": p_key,
                    "point_payload": _base_point(p, snapshot_kind="backfill_frozen"),
                }
            )

    if not entries:
        return 0
    return store.record_week_snapshots_batch(league_id, season, week, entries, force=force)


class PrecomputedCacheStore:
    """Persistent SWR warm cache stored locally and optionally mirrored to Firestore."""

    COLLECTION = "daily_warm_cache"

    def __init__(
        self,
        path: Path,
        *,
        project_id: str | None = None,
        database_id: str | None = None,
        client: Any = None,
        max_entries: int = _MAX_WARM_CACHE_ENTRIES,
    ) -> None:
        self.path = Path(path)
        self.project_id = str(project_id).strip() if project_id else None
        self.database_id = str(database_id).strip() if database_id else None
        self._client = client
        self.max_entries = max(4, int(max_entries))
        self._lock = threading.RLock()
        self._mtime: float | None = None
        self._data: dict[str, Any] = {}

    @staticmethod
    def _doc_id(cache_id: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(cache_id or "").strip())
        return safe[:180] or "default"

    def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        if not self.project_id:
            return None
        try:
            from google.cloud import firestore

            db_arg = self.database_id or "(default)"
            self._client = firestore.Client(project=self.project_id, database=db_arg)
            return self._client
        except Exception:
            return None

    def _read_local(self) -> dict[str, Any]:
        with self._lock:
            if not self.path.exists():
                self._mtime = None
                self._data = {}
                return {}
            try:
                mtime = self.path.stat().st_mtime
            except OSError:
                return copy.deepcopy(self._data)
            if self._mtime is not None and mtime == self._mtime:
                return copy.deepcopy(self._data)
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raw = {}
            except Exception:
                raw = {}
            self._mtime = mtime
            self._data = raw
            return copy.deepcopy(raw)

    def _write_local(self, raw: dict[str, Any]) -> None:
        with self._lock:
            if len(raw) > self.max_entries:
                ordered = sorted(
                    raw.items(),
                    key=lambda kv: float((kv[1] or {}).get("cached_at_epoch", 0.0)),
                    reverse=True,
                )
                raw = dict(ordered[: self.max_entries])
            _atomic_write_json(self.path, raw)
            try:
                self._mtime = self.path.stat().st_mtime
            except OSError:
                self._mtime = None
            self._data = copy.deepcopy(raw)

    def get(
        self,
        cache_id: str,
        *,
        expected_lock_fp: str | None = None,
        max_age_sec: float = 86400.0,
    ) -> dict[str, Any] | None:
        doc_key = self._doc_id(cache_id)
        now_ep = time.time()
        entry: dict[str, Any] | None = None

        raw = self._read_local()
        cand = raw.get(doc_key)
        if isinstance(cand, dict):
            entry = cand

        if entry is None:
            client = self._get_client()
            if client is not None:
                try:
                    snap = client.collection(self.COLLECTION).document(doc_key).get()
                    if snap.exists:
                        data = snap.to_dict() or {}
                        payload_json = data.get("payloadJson")
                        if isinstance(payload_json, str):
                            payload = json.loads(payload_json)
                        else:
                            payload = data.get("payload")
                        if isinstance(payload, dict):
                            entry = {
                                "cached_at_utc": str(data.get("cachedAtUtc") or ""),
                                "cached_at_epoch": float(data.get("cachedAtEpoch") or 0.0),
                                "nba_date_et": str(data.get("nbaDateEt") or ""),
                                "lock_fp": str(data.get("lockFp") or ""),
                                "payload": payload,
                            }
                except Exception:
                    entry = None

        if not isinstance(entry, dict) or not isinstance(entry.get("payload"), dict):
            return None
        age = now_ep - float(entry.get("cached_at_epoch") or 0.0)
        if age > max_age_sec:
            return None
        if expected_lock_fp is not None and str(entry.get("lock_fp") or "") != str(expected_lock_fp):
            return None
        return copy.deepcopy(entry)

    def set(
        self,
        cache_id: str,
        payload: dict[str, Any],
        *,
        lock_fp: str = "",
        nba_date_et: str | None = None,
    ) -> dict[str, Any]:
        doc_key = self._doc_id(cache_id)
        now_ep = time.time()
        now_iso = datetime.fromtimestamp(now_ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        date_et = nba_date_et or pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
        safe_payload = _json_safe_copy(payload)
        entry = {
            "cached_at_utc": now_iso,
            "cached_at_epoch": now_ep,
            "nba_date_et": str(date_et),
            "lock_fp": str(lock_fp or ""),
            "payload": safe_payload,
        }
        try:
            with self._lock:
                raw = self._read_local()
                raw[doc_key] = entry
                self._write_local(raw)
        except Exception:
            pass

        client = self._get_client()
        if client is not None:
            try:
                encoded = json.dumps(safe_payload, separators=(",", ":"))
                if len(encoded.encode("utf-8")) <= _MAX_FIRESTORE_CACHE_BYTES:
                    client.collection(self.COLLECTION).document(doc_key).set(
                        {
                            "cachedAtUtc": now_iso,
                            "cachedAtEpoch": now_ep,
                            "nbaDateEt": str(date_et),
                            "lockFp": str(lock_fp or ""),
                            "payloadJson": encoded,
                        }
                    )
            except Exception:
                pass
        return entry
