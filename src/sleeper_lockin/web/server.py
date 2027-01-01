"""FastAPI server exposing live Sleeper Lock-In analytics & Pro HTML/JS dashboard."""

from __future__ import annotations

import ctypes
import gc
import html
import json
import logging
import math
import os
import re
import sys
import threading
import time
import traceback
import uuid
from collections import deque
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from sleeper_lockin.cli import get_week_date_bounds, load_combined_game_logs, run_fetch_data
from sleeper_lockin.cloud_auth import (
    AuthUser,
    FirebaseRuntimeConfig,
    is_admin_user,
    load_firebase_runtime_config,
    verify_bearer_token,
    verify_bearer_token_detailed,
)
from sleeper_lockin.config import SuiteConfig, load_config
from sleeper_lockin.data.espn import fetch_schedule_range
from sleeper_lockin.data.sleeper import SleeperClient, load_player_bio_map
from sleeper_lockin.engine.backtest import run_walk_forward_backtest
from sleeper_lockin.engine.draft_analyzer import analyze_draft
from sleeper_lockin.engine.lockin_dp import (
    CANONICAL_SLOT_SIMS,
    _canonical_eval_draws,
    _compute_matchup_odds,
    analyze_league_week,
    analyze_matchup,
    compute_weekly_win_trajectory,
    eligible_slots_for_player,
)
from sleeper_lockin.features import V6_FEATURES
from sleeper_lockin.engine.manager_history import analyze_manager_history
from sleeper_lockin.engine.power_rankings import simulate_league_season
from sleeper_lockin.engine.team_guide import build_weekly_team_guide, render_weekly_gameplan_md
from sleeper_lockin.engine.trades import compute_ros_valuations, default_ros_health_prob, evaluate_trade
from sleeper_lockin.engine.waivers import rank_waiver_targets
from sleeper_lockin.engine.weekly_recap import build_weekly_recap
from sleeper_lockin.lock_store import FirestoreLockStateStore, LockStateStore
from sleeper_lockin.model import LockInHybridModel
from sleeper_lockin.snapshot_store import (
    DailySnapshotStore,
    FirestoreDailySnapshotStore,
    PrecomputedCacheStore,
    capture_trajectory_snapshots,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
PLOTLY_CDN_URL = "https://cdn.plot.ly/plotly-2.35.2.min.js"

_CACHE_LOCK = threading.Lock()
_CLOUD_COMPUTE_LOCK = threading.RLock()
_CACHE_STORE: dict[tuple[Any, ...], tuple[float, Any]] = {}
_CACHE_TIMESTAMPS: dict[tuple[Any, ...], tuple[float, str]] = {}
_REVALIDATING_KEYS: set[tuple[Any, ...]] = set()
_REVALIDATE_COOLDOWN_LOCK = threading.Lock()
_REVALIDATE_COOLDOWN: dict[tuple[Any, ...], float] = {}
_BOXSCORE_SYNC_LOCK = threading.Lock()
_LAST_BOXSCORE_SYNC_MONO: float = -1e9
_CACHE_PREFIX_LIMITS: dict[str, int] = {
    "model": 1,
    "logs": 1,
    "snapshot_bundle": 2,
    "matchup_obj": 2,
    "matchup_resp": 3,
    "bootstrap_resp": 4,
    "league_matchups": 2,
    "recap": 6,
    "waivers": 2,
    "ros": 2,
    "rankings": 2,
    "draft_adp": 2,
    "draft": 2,
    "guide": 3,
    "manager_hist_raw": 2,
    "sleeper_user_leagues": 8,
}
_HEAVY_CACHE_PREFIXES: frozenset[str] = frozenset(
    {
        "matchup_obj",
        "matchup_resp",
        "league_matchups",
        "waivers",
        "ros",
        "rankings",
        "manager_hist_raw",
        "draft_adp",
        "draft",
        "guide",
    }
)
_INFLIGHT_LOCKS: dict[tuple[Any, ...], threading.Lock] = {}
_LIBC_HANDLE: Any = None
_LOCK_STORE_GUARD = threading.Lock()
_LOCK_STORES: dict[Path, LockStateStore] = {}
_SNAPSHOT_STORE_GUARD = threading.Lock()
_SNAPSHOT_STORES: dict[tuple[str, str, str], DailySnapshotStore] = {}
_WARM_CACHE_GUARD = threading.Lock()
_WARM_CACHE_STORES: dict[tuple[str, str, str], PrecomputedCacheStore] = {}
_FS_CLIENT_LOCK = threading.Lock()
_FS_CLIENTS: dict[tuple[str, str], Any] = {}
_FS_WEEK_CACHE_LOCK = threading.Lock()
_FS_WEEK_CACHE: dict[tuple[str, str, str, int], tuple[float, dict[str, dict[str, dict[str, Any]]]]] = {}

_CURRENT_AUTH_USER: ContextVar[AuthUser | None] = ContextVar("sleeper_auth_user", default=None)
_AUTH_TOKEN_ERROR: ContextVar[bool] = ContextVar("sleeper_auth_token_error", default=False)
_AUTH_ERROR_CODE: ContextVar[str | None] = ContextVar("sleeper_auth_error_code", default=None)
_AUTH_ERROR_DETAIL: ContextVar[str | None] = ContextVar("sleeper_auth_error_detail", default=None)
_CURRENT_REQUEST_ID: ContextVar[str] = ContextVar("sleeper_request_id", default="")
_CURRENT_FB_CFG: ContextVar[FirebaseRuntimeConfig | None] = ContextVar("sleeper_fb_cfg", default=None)
_CURRENT_FS_CLIENT: ContextVar[Any] = ContextVar("sleeper_fs_client", default=None)

_STRUCTURED_LOG_EXTRA_KEYS = (
    "event",
    "request_id",
    "method",
    "path",
    "query",
    "status_code",
    "duration_ms",
    "auth_error_code",
    "auth_error_detail",
    "has_auth_header",
    "user_uid",
    "user_email",
    "email_verified",
    "admin_emails_configured",
    "check_revoked",
    "project_id",
    "error_type",
    "traceback",
)
_RECENT_ERRORS_LOCK = threading.Lock()
_RECENT_ERRORS: deque[dict[str, Any]] = deque(maxlen=100)
_SERVER_LOGGER = logging.getLogger("sleeper_lockin.server")


class _JSONLogFormatter(logging.Formatter):
    """Single-line JSON log formatter parsed automatically by Google Cloud Logging."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        for key in _STRUCTURED_LOG_EXTRA_KEYS:
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        if record.exc_info and "traceback" not in payload:
            payload["traceback"] = self.formatException(record.exc_info)[:4000]
        return json.dumps(payload, default=str)


def _configure_structured_logging() -> None:
    """Attach a single idempotent JSON stream handler to the `sleeper_lockin` logger."""
    pkg_logger = logging.getLogger("sleeper_lockin")
    pkg_logger.setLevel(logging.INFO)
    if not any(getattr(h, "_sleeper_json_handler", False) for h in pkg_logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_JSONLogFormatter())
        handler._sleeper_json_handler = True  # type: ignore[attr-defined]
        pkg_logger.addHandler(handler)
    pkg_logger.propagate = False


def _record_error_event(severity: str, message: str, **fields: Any) -> dict[str, Any]:
    """Emit a structured log line and append a sanitized copy to `_RECENT_ERRORS`."""
    _configure_structured_logging()
    safe_fields = {k: v for k, v in fields.items() if k in _STRUCTURED_LOG_EXTRA_KEYS and v is not None}
    lvl = logging.ERROR if severity.upper() == "ERROR" else (logging.WARNING if severity.upper() == "WARNING" else logging.INFO)
    _SERVER_LOGGER.log(lvl, message, extra=safe_fields)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "severity": severity.upper(),
        "message": message,
        **safe_fields,
    }
    with _RECENT_ERRORS_LOCK:
        _RECENT_ERRORS.append(entry)
    return entry


def _trim_memory() -> None:
    """Release unreferenced Python, PyArrow, and glibc heap memory back to the OS."""
    gc.collect()
    pa_mod = sys.modules.get("pyarrow")
    if pa_mod is not None:
        try:
            pa_mod.default_memory_pool().release_unused()
        except Exception:
            pass
    if sys.platform.startswith("linux"):
        global _LIBC_HANDLE
        try:
            if _LIBC_HANDLE is None:
                _LIBC_HANDLE = ctypes.CDLL("libc.so.6")
            _LIBC_HANDLE.malloc_trim(0)
        except Exception:
            pass


def _get_firestore_client_singleton(project_id: str, database_id: str | None) -> Any:
    db_key = str(database_id or "(default)").strip() or "(default)"
    key = (str(project_id), db_key)
    with _FS_CLIENT_LOCK:
        client = _FS_CLIENTS.get(key)
        if client is None:
            from google.cloud import firestore

            client = firestore.Client(project=project_id, database=db_key)
            _FS_CLIENTS[key] = client
        return client


def _get_lock_store(
    cfg: SuiteConfig,
    firebase_cfg: FirebaseRuntimeConfig | None = None,
) -> LockStateStore:
    fb_cfg = firebase_cfg if firebase_cfg is not None else _CURRENT_FB_CFG.get()
    if fb_cfg is not None and fb_cfg.enabled and fb_cfg.project_id:
        user = _CURRENT_AUTH_USER.get()
        injected_client = _CURRENT_FS_CLIENT.get()
        client = injected_client if injected_client is not None else (
            _get_firestore_client_singleton(fb_cfg.project_id, fb_cfg.firestore_database_id)
            if user is not None
            else None
        )
        return FirestoreLockStateStore(
            project_id=fb_cfg.project_id,
            database_id=fb_cfg.firestore_database_id,
            owner_uid=user.uid if user is not None else None,
            client=client,
            cache_ttl_sec=15.0,
            shared_cache=_FS_WEEK_CACHE,
            shared_lock=_FS_WEEK_CACHE_LOCK,
        )
    p = cfg.lock_states_path.resolve()
    with _LOCK_STORE_GUARD:
        store = _LOCK_STORES.get(p)
        if store is None:
            store = LockStateStore(p)
            _LOCK_STORES[p] = store
        return store


def _get_snapshot_store(
    cfg: SuiteConfig,
    firebase_cfg: FirebaseRuntimeConfig | None = None,
) -> DailySnapshotStore:
    fb_cfg = firebase_cfg if firebase_cfg is not None else _CURRENT_FB_CFG.get()
    use_fs = bool(fb_cfg is not None and fb_cfg.enabled and fb_cfg.project_id)
    injected_client = _CURRENT_FS_CLIENT.get()
    if use_fs and (injected_client is not None or not os.getenv("PYTEST_CURRENT_TEST")):
        if injected_client is not None:
            return FirestoreDailySnapshotStore(
                project_id=fb_cfg.project_id,
                database_id=fb_cfg.firestore_database_id,
                seed_path=cfg.daily_snapshots_path.resolve(),
                client=injected_client,
                cache_ttl_sec=60.0,
            )
        key = (str(fb_cfg.project_id), str(fb_cfg.firestore_database_id or "(default)"), str(cfg.daily_snapshots_path.resolve()))
        with _SNAPSHOT_STORE_GUARD:
            store = _SNAPSHOT_STORES.get(key)
            if store is None:
                client = _get_firestore_client_singleton(fb_cfg.project_id, fb_cfg.firestore_database_id)
                store = FirestoreDailySnapshotStore(
                    project_id=fb_cfg.project_id,
                    database_id=fb_cfg.firestore_database_id,
                    seed_path=cfg.daily_snapshots_path.resolve(),
                    client=client,
                    cache_ttl_sec=60.0,
                )
                _SNAPSHOT_STORES[key] = store
            return store
    p = cfg.daily_snapshots_path.resolve()
    key = ("local", "", str(p))
    with _SNAPSHOT_STORE_GUARD:
        store = _SNAPSHOT_STORES.get(key)
        if store is None:
            store = DailySnapshotStore(p)
            _SNAPSHOT_STORES[key] = store
        return store


def _get_warm_cache_store(
    cfg: SuiteConfig,
    firebase_cfg: FirebaseRuntimeConfig | None = None,
) -> PrecomputedCacheStore:
    fb_cfg = firebase_cfg if firebase_cfg is not None else _CURRENT_FB_CFG.get()
    use_fs = bool(fb_cfg is not None and fb_cfg.enabled and fb_cfg.project_id)
    injected_client = _CURRENT_FS_CLIENT.get()
    if use_fs and injected_client is not None:
        return PrecomputedCacheStore(
            cfg.warm_cache_path.resolve(),
            project_id=fb_cfg.project_id,
            database_id=fb_cfg.firestore_database_id,
            client=injected_client,
        )
    if use_fs and not os.getenv("PYTEST_CURRENT_TEST"):
        key = (str(fb_cfg.project_id), str(fb_cfg.firestore_database_id or "(default)"), str(cfg.warm_cache_path.resolve()))
        with _WARM_CACHE_GUARD:
            store = _WARM_CACHE_STORES.get(key)
            if store is None:
                client = _get_firestore_client_singleton(fb_cfg.project_id, fb_cfg.firestore_database_id)
                store = PrecomputedCacheStore(
                    cfg.warm_cache_path.resolve(),
                    project_id=fb_cfg.project_id,
                    database_id=fb_cfg.firestore_database_id,
                    client=client,
                )
                _WARM_CACHE_STORES[key] = store
            return store
    p = cfg.warm_cache_path.resolve()
    key = ("local", "", str(p))
    with _WARM_CACHE_GUARD:
        store = _WARM_CACHE_STORES.get(key)
        if store is None:
            store = PrecomputedCacheStore(p)
            _WARM_CACHE_STORES[key] = store
        return store


def clear_caches() -> None:
    """Clear all server-side TTL caches (preserving loaded model singleton)."""
    with _CACHE_LOCK:
        for k in list(_CACHE_STORE.keys()):
            if k[0] != "model":
                _CACHE_STORE.pop(k, None)
                _CACHE_TIMESTAMPS.pop(k, None)
    with _FS_WEEK_CACHE_LOCK:
        _FS_WEEK_CACHE.clear()
    _trim_memory()


def _invalidate_prefix(prefix: str) -> None:
    with _CACHE_LOCK:
        for k in list(_CACHE_STORE.keys()):
            if k[0] == prefix:
                _CACHE_STORE.pop(k, None)
                _CACHE_TIMESTAMPS.pop(k, None)


def _cached(key: tuple[Any, ...], ttl_sec: float, fn) -> Any:
    """Thread-safe bounded LRU+TTL cache helper with single-flight dedup and cloud compute serialization."""
    prefix = str(key[0]) if key else ""
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _CACHE_STORE.get(key)
        if hit is not None and (now - hit[0]) < ttl_sec:
            _CACHE_STORE.pop(key)
            _CACHE_STORE[key] = hit
            return hit[1]
        key_lock = _INFLIGHT_LOCKS.get(key)
        if key_lock is None:
            key_lock = threading.Lock()
            _INFLIGHT_LOCKS[key] = key_lock

    serialize = bool(os.getenv("K_SERVICE")) and prefix in _HEAVY_CACHE_PREFIXES
    evicted = False
    with key_lock:
        now_in = time.monotonic()
        with _CACHE_LOCK:
            hit_in = _CACHE_STORE.get(key)
            if hit_in is not None and (now_in - hit_in[0]) < ttl_sec:
                _CACHE_STORE.pop(key)
                _CACHE_STORE[key] = hit_in
                return hit_in[1]

        lock_ctx = _CLOUD_COMPUTE_LOCK if serialize else None
        if lock_ctx is not None:
            lock_ctx.acquire()
        try:
            if serialize:
                now2 = time.monotonic()
                with _CACHE_LOCK:
                    hit2 = _CACHE_STORE.get(key)
                    if hit2 is not None and (now2 - hit2[0]) < ttl_sec:
                        _CACHE_STORE.pop(key)
                        _CACHE_STORE[key] = hit2
                        return hit2[1]
            val = fn()
            now_store = time.monotonic()
            now_ep = time.time()
            today_et = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
            max_items = _CACHE_PREFIX_LIMITS.get(prefix, 4)
            with _CACHE_LOCK:
                for k_old, (ts_old, _) in list(_CACHE_STORE.items()):
                    if k_old[0] == key[0] and (now_store - ts_old) >= ttl_sec:
                        _CACHE_STORE.pop(k_old, None)
                        _CACHE_TIMESTAMPS.pop(k_old, None)
                        evicted = True
                _CACHE_STORE.pop(key, None)
                _CACHE_STORE[key] = (now_store, val)
                _CACHE_TIMESTAMPS[key] = (now_ep, today_et)
                same_prefix = [k_old for k_old in _CACHE_STORE if k_old[0] == key[0]]
                while len(same_prefix) > max_items:
                    drop_k = same_prefix.pop(0)
                    _CACHE_STORE.pop(drop_k, None)
                    _CACHE_TIMESTAMPS.pop(drop_k, None)
                    evicted = True
        finally:
            if lock_ctx is not None:
                lock_ctx.release()
            with _CACHE_LOCK:
                if _INFLIGHT_LOCKS.get(key) is key_lock:
                    _INFLIGHT_LOCKS.pop(key, None)
    if evicted or prefix in _HEAVY_CACHE_PREFIXES:
        _trim_memory()
    return val


def _format_utc_iso(epoch_ts: float) -> str:
    return datetime.fromtimestamp(float(epoch_ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cached_swr(
    key: tuple[Any, ...],
    fresh_ttl_sec: float,
    stale_ttl_sec: float,
    fn: Callable[[], Any],
    *,
    persistent_store: PrecomputedCacheStore | None = None,
    persistent_id: str | None = None,
    lock_fp: str = "",
    allow_bg_thread: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Stale-while-revalidate cache backed by in-memory LRU and optional persistent warm cache."""
    prefix = str(key[0]) if key else ""
    now_mono = time.monotonic()
    now_ep = time.time()
    today_et = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")

    def _store_mem(val_in: Any, ep_ts: float, date_et: str) -> None:
        max_items = _CACHE_PREFIX_LIMITS.get(prefix, 4)
        with _CACHE_LOCK:
            _CACHE_STORE.pop(key, None)
            _CACHE_STORE[key] = (now_mono - max(0.0, now_ep - ep_ts), val_in)
            _CACHE_TIMESTAMPS[key] = (ep_ts, date_et)
            same_prefix = [k_old for k_old in _CACHE_STORE if k_old[0] == key[0]]
            while len(same_prefix) > max_items:
                drop_k = same_prefix.pop(0)
                _CACHE_STORE.pop(drop_k, None)
                _CACHE_TIMESTAMPS.pop(drop_k, None)

    def _spawn_bg_refresh() -> None:
        if not allow_bg_thread or os.getenv("PYTEST_CURRENT_TEST"):
            return
        with _CACHE_LOCK:
            if key in _REVALIDATING_KEYS:
                return
            _REVALIDATING_KEYS.add(key)

        def _worker() -> None:
            serialize = bool(os.getenv("K_SERVICE")) and prefix in _HEAVY_CACHE_PREFIXES
            lock_ctx = _CLOUD_COMPUTE_LOCK if serialize else None
            if lock_ctx is not None:
                lock_ctx.acquire()
            try:
                fresh_val = fn()
                fresh_ep = time.time()
                fresh_et = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
                max_items = _CACHE_PREFIX_LIMITS.get(prefix, 4)
                with _CACHE_LOCK:
                    _CACHE_STORE.pop(key, None)
                    _CACHE_STORE[key] = (time.monotonic(), fresh_val)
                    _CACHE_TIMESTAMPS[key] = (fresh_ep, fresh_et)
                    same_prefix = [k_old for k_old in _CACHE_STORE if k_old[0] == key[0]]
                    while len(same_prefix) > max_items:
                        drop_k = same_prefix.pop(0)
                        _CACHE_STORE.pop(drop_k, None)
                        _CACHE_TIMESTAMPS.pop(drop_k, None)
                if persistent_store is not None and persistent_id and isinstance(fresh_val, dict):
                    persistent_store.set(persistent_id, fresh_val, lock_fp=lock_fp, nba_date_et=fresh_et)
            except Exception:
                pass
            finally:
                if lock_ctx is not None:
                    lock_ctx.release()
                with _CACHE_LOCK:
                    _REVALIDATING_KEYS.discard(key)

        threading.Thread(target=_worker, daemon=True, name=f"swr-{prefix}").start()

    with _CACHE_LOCK:
        hit = _CACHE_STORE.get(key)
        meta_ts = _CACHE_TIMESTAMPS.get(key)
        if hit is not None:
            _CACHE_STORE.pop(key)
            _CACHE_STORE[key] = hit
            ep_ts = meta_ts[0] if meta_ts else (now_ep - max(0.0, now_mono - hit[0]))
            date_et = meta_ts[1] if meta_ts else today_et
            age = max(0.0, now_ep - ep_ts)
            if age < fresh_ttl_sec and date_et == today_et:
                return hit[1], {
                    "status": "fresh",
                    "cached_at_utc": _format_utc_iso(ep_ts),
                    "age_sec": round(age, 1),
                    "needs_revalidate": False,
                }
            if age < stale_ttl_sec:
                stale_val = hit[1]
            else:
                stale_val = None
        else:
            stale_val = None
            ep_ts = now_ep
            date_et = today_et

    if stale_val is not None:
        _spawn_bg_refresh()
        return stale_val, {
            "status": "stale_revalidating",
            "cached_at_utc": _format_utc_iso(ep_ts),
            "age_sec": round(max(0.0, now_ep - ep_ts), 1),
            "needs_revalidate": True,
        }

    # Check persistent warm cache on cold memory miss
    if persistent_store is not None and persistent_id:
        persisted = persistent_store.get(
            persistent_id,
            expected_lock_fp=lock_fp,
            max_age_sec=stale_ttl_sec,
        )
        if persisted is not None:
            p_val = persisted["payload"]
            p_ep = float(persisted.get("cached_at_epoch") or now_ep)
            p_et = str(persisted.get("nba_date_et") or today_et)
            p_age = max(0.0, now_ep - p_ep)
            _store_mem(p_val, p_ep, p_et)
            is_fresh = (p_age < fresh_ttl_sec) and (p_et == today_et)
            if not is_fresh:
                _spawn_bg_refresh()
            return p_val, {
                "status": "warm_fresh" if is_fresh else "stale_revalidating",
                "cached_at_utc": str(persisted.get("cached_at_utc") or _format_utc_iso(p_ep)),
                "age_sec": round(p_age, 1),
                "needs_revalidate": not is_fresh,
            }

    val = _cached(key, fresh_ttl_sec, fn)
    c_ep = time.time()
    c_et = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    if persistent_store is not None and persistent_id and isinstance(val, dict):
        persistent_store.set(persistent_id, val, lock_fp=lock_fp, nba_date_et=c_et)
    return val, {
        "status": "computed",
        "cached_at_utc": _format_utc_iso(c_ep),
        "age_sec": 0.0,
        "needs_revalidate": False,
    }


def _maybe_sync_recent_boxscores(cfg: SuiteConfig, force: bool = False) -> bool:
    """Incrementally sync latest ESPN boxscores if local Parquet trails the latest completed NBA day."""
    global _LAST_BOXSCORE_SYNC_MONO
    if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("SLEEPER_DISABLE_AUTO_SYNC") == "1":
        return False
    now_mono = time.monotonic()
    with _BOXSCORE_SYNC_LOCK:
        if not force and (now_mono - _LAST_BOXSCORE_SYNC_MONO) < 1800.0:
            return False
        now_et = pd.Timestamp.now(tz="America/New_York")
        latest_final_date = (now_et - pd.Timedelta(hours=3)).strftime("%Y-%m-%d")
        needs_sync = bool(force)
        if not needs_sync:
            if not cfg.game_logs_26_27_path.exists():
                needs_sync = True
            else:
                try:
                    df_chk = pd.read_parquet(cfg.game_logs_26_27_path, columns=["game_date"])
                    if len(df_chk) == 0:
                        needs_sync = True
                    else:
                        max_dt = pd.to_datetime(df_chk["game_date"]).max().strftime("%Y-%m-%d")
                        needs_sync = max_dt < latest_final_date
                except Exception:
                    needs_sync = True
        if not needs_sync:
            _LAST_BOXSCORE_SYNC_MONO = now_mono
            return False
        try:
            run_fetch_data(cfg, include_prev_season=False)
            _invalidate_prefix("logs")
            _invalidate_prefix("snapshot_bundle")
            _LAST_BOXSCORE_SYNC_MONO = time.monotonic()
            return True
        except Exception:
            return False


def _sanitize(obj: Any) -> Any:
    """Recursively convert numpy/pandas/NaN/Inf values into strict JSON-safe types."""
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, pd.Timestamp):
        return None if pd.isna(obj) else obj.isoformat()
    if isinstance(obj, np.ndarray):
        return [_sanitize(x) for x in obj.tolist()]
    if isinstance(obj, pd.DataFrame):
        return [_sanitize(rec) for rec in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return [_sanitize(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize(x) for x in obj]
    if pd.isna(obj) if not isinstance(obj, str) else False:
        return None
    return obj


def _explain_decision(d: dict[str, Any], win_prob: float | None) -> dict[str, str]:
    """Generate structured decision tone, pill, and plain-English explanation HTML."""
    rec = str(d.get("recommendation", ""))
    cur = d.get("current_score")
    ev_cut = float(d.get("ev_cutoff", 0.0))
    win_cut = float(d["win_opt_cutoff"]) if d.get("win_opt_cutoff") is not None else ev_cut
    delta = d.get("win_prob_delta")
    delta_txt = f"{delta * 100:+.1f}% Win%" if delta is not None else ""
    wp_pct = (win_prob * 100.0) if win_prob is not None else 50.0
    best_slot = d.get("best_lock_slot")
    slot_reason = d.get("slot_reason")
    posture_lbl = d.get("slot_posture_label")

    if rec == "LOCK":
        if cur is not None and float(cur) < ev_cut:
            why = (
                f"Lock <b>{float(cur):.1f}</b> ({html.escape(delta_txt)}). Pure EV prefers passing below <b>{ev_cut:.1f}</b>, "
                f"but at <b>{wp_pct:.0f}%</b> win odds your Win%-optimal floor drops to <b>{win_cut:.1f}</b> to protect the lead."
            )
        else:
            why = (
                f"Lock <b>{float(cur):.1f}</b> ({html.escape(delta_txt)}). Clears both your EV cutoff (<b>{ev_cut:.1f}</b>) "
                f"and Win%-optimal cutoff (<b>{win_cut:.1f}</b>) ahead of {html.escape(str(d.get('next_game', '')))} "
                f"(proj <b>{float(d.get('next_pred', 0.0)):.1f}</b>)."
            )
        if slot_reason:
            why += f"<br><span class=\"call-slot-note\">{html.escape(str(slot_reason))}</span>"
        slot_tag = f" → {best_slot}" if best_slot else ""
        return {"tone": "lock", "pill": f"LOCK{slot_tag} {delta_txt}".strip(), "why_html": why}

    if rec == "PASS":
        if cur is not None and float(cur) >= ev_cut:
            why = (
                f"Pass <b>{float(cur):.1f}</b> ({html.escape(delta_txt)}). Even though it beats raw EV (<b>{ev_cut:.1f}</b>), "
                f"chasing ceiling in {html.escape(str(d.get('next_game', '')))} (proj <b>{float(d.get('next_pred', 0.0)):.1f}</b>) "
                f"raises your win odds."
            )
        else:
            why = (
                f"Pass <b>{float(cur):.1f}</b> ({html.escape(delta_txt)}). Next game {html.escape(str(d.get('next_game', '')))} "
                f"projects <b>{float(d.get('next_pred', 0.0)):.1f}</b> "
                f"(68% range {float(d.get('next_q16', 0.0)):.1f}–{float(d.get('next_q84', 0.0)):.1f}); "
                f"target <b>{win_cut:.1f}+</b> to lock."
            )
        if best_slot:
            why += (
                f"<br><span class=\"call-slot-note\">If locking early, best slot: <b>{html.escape(str(best_slot))}</b>"
                + (f" ({html.escape(str(posture_lbl))})" if posture_lbl else "")
                + ".</span>"
            )
        return {"tone": "pass", "pill": f"PASS {delta_txt}".strip(), "why_html": why}

    return {"tone": "info", "pill": rec, "why_html": ""}


def _format_slot_tooltip(d: dict[str, Any] | None) -> str | None:
    if not d:
        return None
    opts = d.get("slot_options") or []
    if not opts:
        return None
    avail = [o for o in opts if o.get("available")]
    unavail = [str(o["slot"]) for o in opts if not o.get("available")]
    parts: list[str] = []
    if d.get("holistic_slot"):
        parts.append(f"Holistic Plan → {d['holistic_slot']}")
    parts.append(f"Posture: {d.get('slot_posture_label') or 'Balanced EV'}")
    for o in avail[:4]:
        tag = " (Best)" if o.get("is_best") else ""
        ev_diff = "" if o.get("is_best") else f" [{float(o.get('flex_ev_vs_best', 0.0)):+.1f} EV]"
        parts.append(
            f"{o['slot']}{tag}: Flex EV {float(o['flex_ev']):.1f} "
            f"(P10 {float(o['flex_p10']):.0f} / P90 {float(o['flex_p90']):.0f}){ev_diff}"
        )
    if unavail:
        parts.append(f"Occupied: {', '.join(unavail)}")
    return " · ".join(parts)


def _player_schedule_metrics(p: Any, is_locked: bool) -> dict[str, Any]:
    """Build weekly range (P10-P90) & per-game remaining schedule EV/Range/Cut summary."""
    status_str = str(getattr(p, "status", "") or "")
    if is_locked:
        ev_range = f"{float(p.sleeper_score):.1f} (Locked)"
    elif status_str == "WEEK_DONE":
        ev_range = f"{float(p.sleeper_score):.1f} (Final)"
    elif float(p.ev_total) <= 0.0:
        ev_range = "—"
    else:
        draws = np.asarray(p.draws, dtype=float)
        if len(draws) > 0:
            ev_range = f"{float(np.percentile(draws, 10)):.0f}–{float(np.percentile(draws, 90)):.0f}"
        else:
            ev_range = "—"

    rem_games = list(getattr(p, "remaining_games", None) or [])
    if not rem_games:
        return {
            "ev_range": ev_range,
            "rem_schedule": "Done (Swappable)" if status_str == "WEEK_DONE" else "Week Complete",
            "rem_schedule_tooltip": None,
            "rem_games_detail": [],
        }

    compact_parts: list[str] = []
    tip_parts: list[str] = []
    detail_list: list[dict[str, Any]] = []
    for g in rem_games:
        lbl = str(g.get("label", ""))
        mu = float(g.get("mu", 0.0))
        q16 = float(g.get("q16", mu))
        q84 = float(g.get("q84", mu))
        cut = g.get("ev_cutoff")
        mins = float(g.get("pred_minutes", 0.0))
        ou = float(g.get("vegas_total", 0.0))
        p_play_g = g.get("p_play")
        play_pct = round(float(p_play_g) * 100.0, 1) if p_play_g is not None else None
        is_b2b_g = bool(float(g.get("is_b2b", 0.0) or 0.0) >= 0.5)
        cut_txt = f", cut {float(cut):.1f}" if cut is not None else ""
        compact_parts.append(f"{lbl}: {mu:.1f} ({q16:.0f}–{q84:.0f}{cut_txt})")
        risk_txt = ""
        if play_pct is not None:
            risk_txt += f" · Play {play_pct:.0f}%"
        if is_b2b_g:
            risk_txt += " · B2B"
        tip_parts.append(
            f"{lbl} → EV {mu:.1f} | 68% {q16:.0f}–{q84:.0f} | "
            + (f"Lock Cut {float(cut):.1f} | " if cut is not None else "Final Game | ")
            + f"{mins:.0f}m · O/U {ou:.0f}{risk_txt}"
        )
        detail_list.append(
            {
                "label": lbl,
                "date": str(g.get("date") or ""),
                "tipoff_utc": str(g.get("tipoff_utc") or ""),
                "mu": round(mu, 1),
                "q16": round(q16, 1),
                "q84": round(q84, 1),
                "ev_cutoff": round(float(cut), 1) if cut is not None else None,
                "pred_minutes": round(mins, 1),
                "vegas_total": round(ou, 1),
                "play_prob_pct": play_pct,
                "is_b2b": is_b2b_g,
            }
        )

    return {
        "ev_range": ev_range,
        "rem_schedule": " · ".join(compact_parts),
        "rem_schedule_tooltip": " || ".join(tip_parts),
        "rem_games_detail": detail_list,
    }


def _get_cfg(league_id: str | None = None, user: str | None = None) -> SuiteConfig:
    return load_config(league_id=league_id or None, username=user or None)


def _load_model_cached(cfg: SuiteConfig) -> LockInHybridModel:
    if not cfg.model_path.exists():
        raise HTTPException(status_code=503, detail=f"Model artifact not found at {cfg.model_path}. Run `sleeper-lockin train`.")
    return _cached(("model", str(cfg.model_path)), 86400.0, lambda: LockInHybridModel.load(cfg.model_path))


def _load_logs_cached(cfg: SuiteConfig) -> pd.DataFrame:
    return _cached(("logs", str(cfg.data_dir)), 1800.0, lambda: load_combined_game_logs(cfg))


def _load_snapshot_bundles(cfg: SuiteConfig, week: int | None):
    wk_key = week if week and week > 0 else None

    def _fetch():
        client = SleeperClient(cache_dir=cfg.cache_dir)
        snap = client.get_league_snapshot(cfg.league_id, week=wk_key)
        wk_start, wk_end = get_week_date_bounds(snap.season_start_date, snap.week)
        nxt_start, nxt_end = get_week_date_bounds(snap.season_start_date, snap.week + 1)
        po_start, _ = get_week_date_bounds(snap.season_start_date, snap.playoff_week_start)
        _, po_end = get_week_date_bounds(snap.season_start_date, snap.playoff_week_start + 2)

        wk_sched = fetch_schedule_range(
            wk_start, wk_end, cache_path=cfg.cache_dir / f"sched_wk_{snap.week}.parquet", cache_ttl_hours=0.15
        )
        nxt_sched = fetch_schedule_range(
            nxt_start, nxt_end, cache_path=cfg.cache_dir / f"sched_wk_{snap.week + 1}.parquet", cache_ttl_hours=6.0
        )
        fut_sched = fetch_schedule_range(
            wk_start, po_end, cache_path=cfg.cache_dir / f"sched_ros_{snap.season}.parquet", cache_ttl_hours=12.0
        )
        return snap, wk_sched, nxt_sched, fut_sched, po_start, po_end

    return _cached(("snapshot_bundle", cfg.league_id, wk_key), 600.0, _fetch)


def _load_ros_cached(cfg: SuiteConfig, week: int | None):
    snap, _, _, fut_sched, po_start, po_end = _load_snapshot_bundles(cfg, week)
    mdl = _load_model_cached(cfg)
    logs = _load_logs_cached(cfg)

    def _compute_ros():
        return compute_ros_valuations(
            history_df=logs,
            future_schedule_df=fut_sched,
            playoff_start_date=po_start,
            playoff_end_date=po_end,
            snapshot=snap,
            model=mdl,
            seed=cfg.seed,
        )

    return _cached(("ros", cfg.league_id, snap.week, str(cfg.model_path)), 1800.0, _compute_ros)


def _load_ros_and_rankings_cached(cfg: SuiteConfig, week: int | None):
    snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, week)
    ros_df = _load_ros_cached(cfg, week)

    def _compute_pr():
        client = SleeperClient(cache_dir=cfg.cache_dir)
        return simulate_league_season(
            snap,
            ros_df,
            client=client,
            n_sims=cfg.season_sims,
            seed=cfg.seed,
            use_healthy_only=False,
        )

    pr_df = _cached(("rankings", cfg.league_id, snap.week, False), 1800.0, _compute_pr)
    return ros_df, pr_df


def _load_draft_and_adp_cached(cfg: SuiteConfig, season: str, scoring: dict[str, float]):
    scoring_items = tuple(sorted((k, float(v)) for k, v in scoring.items()))

    def _fetch():
        client = SleeperClient(cache_dir=cfg.cache_dir)
        drafts = client.get_league_drafts(cfg.league_id)
        if not drafts:
            return [], {}
        picks = client.get_draft_picks(str(drafts[0]["draft_id"]))
        adp_map = client.get_season_adp_projections(season, scoring=dict(scoring_items))
        return picks, adp_map

    return _cached(("draft_adp", cfg.league_id, season, scoring_items), 3600.0, _fetch)


def _load_manager_history_cached(cfg: SuiteConfig):
    return _cached(
        ("manager_hist_raw", cfg.league_id),
        1800.0,
        lambda: SleeperClient(cache_dir=cfg.cache_dir).get_league_weekly_history(cfg.league_id),
    )


def _sample_draws(arr: np.ndarray | list[float], max_points: int = 1500) -> list[float]:
    a = np.asarray(arr, dtype=float)
    if len(a) == 0:
        return []
    step = max(1, len(a) // max_points)
    return [round(float(x), 1) for x in a[::step][:max_points]]


_LEAGUE_ID_PATTERN = r"^[A-Za-z0-9_-]+$"
_SLOT_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _validate_clean_player_id(v: str) -> str:
    s = str(v or "").strip()
    if not s:
        raise ValueError("player_id cannot be blank")
    return s


def _validate_clean_slot(v: str | None) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    if len(s) > 16 or not _SLOT_RE.match(s):
        raise ValueError("slot contains invalid characters or exceeds 16 chars")
    return s


class MatchupRequest(BaseModel):
    league_id: str | None = Field(default=None, max_length=64, pattern=_LEAGUE_ID_PATTERN)
    week: int | None = Field(default=None, ge=1, le=30)
    user: str | None = Field(default=None, max_length=64)
    locked_overrides: dict[str, bool] | None = None
    opp_locked_overrides: dict[str, bool] | None = None
    locked_slots: dict[str, str] | None = None
    opp_locked_slots: dict[str, str] | None = None
    locked_scores: dict[str, float] | None = None
    opp_locked_scores: dict[str, float] | None = None
    locked_game_labels: dict[str, str] | None = None
    opp_locked_game_labels: dict[str, str] | None = None
    simulate: bool = False
    slot_sims: int | None = Field(default=None, ge=100, le=50000)

    @model_validator(mode="after")
    def _validate_override_dicts(self) -> "MatchupRequest":
        for name in (
            "locked_overrides",
            "opp_locked_overrides",
            "locked_slots",
            "opp_locked_slots",
            "locked_scores",
            "opp_locked_scores",
            "locked_game_labels",
            "opp_locked_game_labels",
        ):
            mapping = getattr(self, name)
            if mapping is None:
                continue
            if len(mapping) > 50:
                raise ValueError(f"{name} exceeds maximum of 50 entries")
            for k in mapping:
                if not isinstance(k, str) or not (1 <= len(k) <= 64):
                    raise ValueError(f"{name} keys must be 1..64 characters")
        for name in ("locked_slots", "opp_locked_slots"):
            mapping = getattr(self, name)
            if mapping:
                for val in mapping.values():
                    if len(str(val)) > 16:
                        raise ValueError(f"{name} values must be <= 16 characters")
        for name in ("locked_game_labels", "opp_locked_game_labels"):
            mapping = getattr(self, name)
            if mapping:
                for val in mapping.values():
                    if len(str(val)) > 128:
                        raise ValueError(f"{name} values must be <= 128 characters")
        for name in ("locked_scores", "opp_locked_scores"):
            mapping = getattr(self, name)
            if mapping:
                for val in mapping.values():
                    if not math.isfinite(val) or val < -500.0 or val > 500.0:
                        raise ValueError(f"{name} values must be finite numbers in [-500, 500]")
        return self


class LockUpdateRequest(BaseModel):
    league_id: str | None = Field(default=None, max_length=64, pattern=_LEAGUE_ID_PATTERN)
    week: int | None = Field(default=None, ge=1, le=30)
    roster_id: int = Field(ge=1, le=64)
    player_id: str = Field(min_length=1, max_length=64)
    locked: bool | None = None
    slot: str | None = Field(default=None, max_length=16)
    score: float | None = Field(default=None, ge=-500.0, le=500.0, allow_inf_nan=False)
    game_label: str | None = Field(default=None, max_length=128)

    @field_validator("player_id")
    @classmethod
    def _clean_pid(cls, v: str) -> str:
        return _validate_clean_player_id(v)

    @field_validator("slot")
    @classmethod
    def _clean_slot(cls, v: str | None) -> str | None:
        return _validate_clean_slot(v)


class LockBatchItem(BaseModel):
    player_id: str = Field(min_length=1, max_length=64)
    locked: bool | None = True
    slot: str | None = Field(default=None, max_length=16)
    score: float | None = Field(default=None, ge=-500.0, le=500.0, allow_inf_nan=False)
    game_label: str | None = Field(default=None, max_length=128)

    @field_validator("player_id")
    @classmethod
    def _clean_pid(cls, v: str) -> str:
        return _validate_clean_player_id(v)

    @field_validator("slot")
    @classmethod
    def _clean_slot(cls, v: str | None) -> str | None:
        return _validate_clean_slot(v)


class LockBatchRequest(BaseModel):
    league_id: str | None = Field(default=None, max_length=64, pattern=_LEAGUE_ID_PATTERN)
    week: int | None = Field(default=None, ge=1, le=30)
    roster_id: int = Field(ge=1, le=64)
    locks: list[LockBatchItem] = Field(default_factory=list, max_length=50)


class TradeEvaluateRequest(BaseModel):
    league_id: str | None = None
    week: int | None = None
    user: str | None = None
    partner: str
    give_a_ids: list[str] = Field(default_factory=list)
    give_b_ids: list[str] = Field(default_factory=list)
    use_healthy_only: bool = False
    health_overrides: dict[str, float] = Field(default_factory=dict)


class RevalidateRequest(BaseModel):
    league_id: str | None = Field(default=None, max_length=64, pattern=_LEAGUE_ID_PATTERN)
    week: int | None = Field(default=None, ge=1, le=30)
    user: str | None = Field(default=None, max_length=64)
    slot_sims: int | None = Field(default=None, ge=100, le=50000)
    sync_boxscores: bool = False


def _resolve_slot_sims(slot_sims: int | None) -> int:
    if slot_sims is None or not isinstance(slot_sims, (int, float, str)):
        return int(CANONICAL_SLOT_SIMS)
    return max(200, min(10_000, int(slot_sims)))


def _sim_config_payload(cfg: SuiteConfig, slot_sims: int | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if cfg.model_meta_path.exists():
        try:
            meta = json.loads(cfg.model_meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    eff_slot_sims = _resolve_slot_sims(slot_sims)
    return {
        "canonical_slot_sims": eff_slot_sims,
        "dp_sims": int(cfg.n_sims),
        "season_sims": int(cfg.season_sims),
        "model_version": str(meta.get("version", "v6.2")),
        "n_features": int(meta.get("n_features", len(V6_FEATURES))),
        "n_training_rows": meta.get("n_training_rows"),
        "date_min": meta.get("date_min"),
        "date_max": meta.get("date_max"),
        "tier_scales": meta.get("tier_scales") or {},
        "minutes_feature_importance": meta.get("minutes_feature_importance") or [],
    }


def _resolve_team(snap, username: str | None):
    """Find team matching username, falling back to standings leader when absent in another user's league."""
    teams_sorted = sorted(
        snap.teams.values(),
        key=lambda t: (-t.wins, t.losses, -t.fpts, t.display_name),
    )
    if username and str(username).strip():
        try:
            return snap.find_team_by_username(str(username))
        except Exception:
            pass
    return teams_sorted[0]


def _compute_matchup_object(
    cfg: SuiteConfig,
    week: int | None,
    user: str | None,
    locked_overrides: dict[str, bool] | None = None,
    opp_locked_overrides: dict[str, bool] | None = None,
    locked_slots: dict[str, str] | None = None,
    opp_locked_slots: dict[str, str] | None = None,
    locked_scores: dict[str, float] | None = None,
    opp_locked_scores: dict[str, float] | None = None,
    slot_sims: int | None = None,
    capture_snapshots: bool = False,
):
    eff_slot_sims = _resolve_slot_sims(slot_sims)
    snap, wk_sched, _, _, _, _ = _load_snapshot_bundles(cfg, week)
    model = _load_model_cached(cfg)
    raw_df = _load_logs_cached(cfg)
    my_team = _resolve_team(snap, user or cfg.username)
    opp_team = snap.find_opponent(my_team.roster_id)
    store = _get_lock_store(cfg)
    snap_store = _get_snapshot_store(cfg) if opp_team is not None else None

    my_locks = (
        dict(locked_overrides)
        if locked_overrides is not None
        else store.get_roster_locks(snap.league_id, snap.season, snap.week, my_team.roster_id)
    )
    opp_locks = (
        dict(opp_locked_overrides)
        if opp_locked_overrides is not None
        else (
            store.get_roster_locks(snap.league_id, snap.season, snap.week, opp_team.roster_id)
            if opp_team
            else {}
        )
    )
    my_slots = (
        dict(locked_slots)
        if locked_slots is not None
        else store.get_roster_locked_slots(snap.league_id, snap.season, snap.week, my_team.roster_id)
    )
    opp_slots = (
        dict(opp_locked_slots)
        if opp_locked_slots is not None
        else (
            store.get_roster_locked_slots(snap.league_id, snap.season, snap.week, opp_team.roster_id)
            if opp_team
            else {}
        )
    )
    my_scores = (
        {str(k): float(v) for k, v in locked_scores.items() if v is not None}
        if locked_scores is not None
        else store.get_roster_locked_scores(snap.league_id, snap.season, snap.week, my_team.roster_id)
    )
    opp_scores = (
        {str(k): float(v) for k, v in opp_locked_scores.items() if v is not None}
        if opp_locked_scores is not None
        else (
            store.get_roster_locked_scores(snap.league_id, snap.season, snap.week, opp_team.roster_id)
            if opp_team
            else {}
        )
    )

    saved_snaps = (
        snap_store.get_matchup_snapshots(snap.league_id, snap.season, snap.week, my_team.roster_id, opp_team.roster_id)
        if (snap_store is not None and opp_team is not None)
        else None
    )

    lock_fp = (
        tuple(sorted((str(k), bool(v)) for k, v in my_locks.items())),
        tuple(sorted((str(k), bool(v)) for k, v in opp_locks.items())),
        tuple(sorted((str(k), str(v)) for k, v in my_slots.items())),
        tuple(sorted((str(k), str(v)) for k, v in opp_slots.items())),
        tuple(sorted((str(k), round(float(v), 2)) for k, v in my_scores.items())),
        tuple(sorted((str(k), round(float(v), 2)) for k, v in opp_scores.items())),
    )
    matchup = _cached(
        ("matchup_obj", snap.league_id, snap.week, my_team.roster_id, opp_team.roster_id if opp_team else None, eff_slot_sims, lock_fp),
        600.0,
        lambda: analyze_matchup(
            my_team=my_team,
            opp_team=opp_team,
            snapshot=snap,
            history_df=raw_df,
            week_schedule_df=wk_sched,
            model=model,
            locked_overrides=my_locks,
            opp_locked_overrides=opp_locks,
            locked_slots=my_slots,
            opp_locked_slots=opp_slots,
            locked_scores=my_scores,
            opp_locked_scores=opp_scores,
            n_sims=cfg.n_sims,
            seed=cfg.seed,
            slot_sims=eff_slot_sims,
            saved_snapshots=saved_snaps,
        ),
    )
    if capture_snapshots and snap_store is not None and opp_team is not None and matchup.get("win_trajectory"):
        recorded = capture_trajectory_snapshots(
            snap_store,
            snap.league_id,
            snap.season,
            snap.week,
            my_team.roster_id,
            opp_team.roster_id,
            matchup["win_trajectory"],
            wk_sched,
        )
        if recorded > 0:
            updated_snaps = snap_store.get_matchup_snapshots(
                snap.league_id, snap.season, snap.week, my_team.roster_id, opp_team.roster_id
            )
            matchup = dict(matchup)
            matchup["win_trajectory"] = compute_weekly_win_trajectory(
                my_res=matchup["my"],
                opp_res=matchup["opp"],
                history_df=raw_df,
                week_schedule_df=wk_sched,
                scoring=snap.scoring_settings,
                team_a_name=my_team.display_name,
                team_b_name=opp_team.display_name,
                saved_snapshots=updated_snaps,
            )
    return snap, wk_sched, my_team, opp_team, matchup, my_locks, opp_locks, my_slots, opp_slots


def _resolve_matchup_odds(matchup_obj: dict[str, Any]) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    """Extract (win_prob, win_prob_low, win_prob_high, margin_mean, margin_sd) with odds fallback."""
    wp = matchup_obj.get("win_prob")
    wp_low = matchup_obj.get("win_prob_low")
    wp_high = matchup_obj.get("win_prob_high")
    margin_mean = matchup_obj.get("margin_mean")
    margin_sd = matchup_obj.get("margin_sd")
    my_res = matchup_obj.get("my")
    opp_res = matchup_obj.get("opp")
    if opp_res and wp is not None and (wp_low is None or wp_high is None or margin_sd is None):
        odds_fb = _compute_matchup_odds(_canonical_eval_draws(my_res), _canonical_eval_draws(opp_res))
        wp_low = odds_fb["win_prob_low"]
        wp_high = odds_fb["win_prob_high"]
        margin_sd = round(float(odds_fb["margin_sd"]), 1)
    return wp, wp_low, wp_high, margin_mean, margin_sd


def _norm_slot(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip().upper()
    return None if (not s or s == "AUTO") else s


def _norm_score(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    return round(v, 2) if math.isfinite(v) else None


def _norm_label(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    return s or None


def _diff_lock_states(
    eff_locks: dict[str, bool],
    eff_slots: dict[str, str],
    eff_scores: dict[str, float],
    eff_labels: dict[str, str],
    disk_locks: dict[str, bool],
    disk_slots: dict[str, str],
    disk_scores: dict[str, float],
    disk_labels: dict[str, str],
    res_obj: dict[str, Any] | None,
    snap: Any,
    side: str,
    roster_id: int | None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Compute per-player diffs between simulated effective lock state and persisted disk state."""
    all_pids = sorted(
        set(eff_locks.keys())
        | set(disk_locks.keys())
        | set(eff_slots.keys())
        | set(disk_slots.keys())
        | set(eff_scores.keys())
        | set(disk_scores.keys())
        | set(eff_labels.keys())
        | set(disk_labels.keys())
    )
    plans = res_obj.get("plans", {}) if res_obj else {}
    changes: list[dict[str, Any]] = []
    mod_map: dict[str, str] = {}

    for pid in all_pids:
        e_l = eff_locks.get(pid)
        d_l = disk_locks.get(pid)
        e_locked = e_l is True
        d_locked = d_l is True
        e_slot = _norm_slot(eff_slots.get(pid)) if e_locked else None
        d_slot = _norm_slot(disk_slots.get(pid)) if d_locked else None
        e_score = _norm_score(eff_scores.get(pid)) if e_locked else None
        d_score = _norm_score(disk_scores.get(pid)) if d_locked else None
        e_label = _norm_label(eff_labels.get(pid)) if (e_locked and e_score is not None) else None
        d_label = _norm_label(disk_labels.get(pid)) if (d_locked and d_score is not None) else None

        if (
            e_l == d_l
            and e_slot == d_slot
            and e_score == d_score
            and e_label == d_label
        ):
            continue

        if e_locked and not d_locked:
            action = "lock"
        elif not e_locked and d_locked:
            action = "unlock"
        elif e_l is False and d_l is None:
            action = "unlock"
        else:
            action = "modify"

        plan = plans.get(pid)
        if plan is not None:
            p_name = str(plan.player_name)
            disp_score = round(float(e_score if e_score is not None else plan.sleeper_score), 1)
            eff_slot_disp = e_slot or str(plan.slot or "") or None
        else:
            p_info = snap.players_db.get(pid) if snap is not None else None
            p_name = str(p_info.full_name) if p_info is not None else str(pid)
            disp_score = round(float(e_score), 1) if e_score is not None else None
            eff_slot_disp = e_slot

        mod_map[pid] = action
        changes.append(
            {
                "side": side,
                "roster_id": roster_id,
                "player_id": pid,
                "player_name": p_name,
                "action": action,
                "slot": e_slot,
                "display_slot": eff_slot_disp,
                "score": round(float(e_score), 1) if e_score is not None else None,
                "display_score": disp_score,
                "game_label": e_label,
                "prev_locked": d_l,
                "prev_slot": d_slot,
                "prev_score": round(float(d_score), 1) if d_score is not None else None,
                "prev_game_label": d_label,
            }
        )
    return changes, mod_map


def create_app(
    firebase_config: FirebaseRuntimeConfig | None = None,
    token_verifier: Callable[[str], dict[str, Any]] | None = None,
    firestore_client: Any = None,
) -> FastAPI:
    from starlette.middleware.gzip import GZipMiddleware

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        if os.getenv("K_SERVICE") and not os.getenv("PYTEST_CURRENT_TEST"):
            def _warm_boot() -> None:
                try:
                    c = load_config()
                    if c.model_path.exists():
                        _load_model_cached(c)
                    _load_logs_cached(c)
                except Exception:
                    pass

            threading.Thread(target=_warm_boot, daemon=True, name="cloudrun-prewarm").start()
        yield

    _configure_structured_logging()
    app = FastAPI(title="Sleeper NBA Lock-In Pro Suite", version="0.6.0", lifespan=_lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    fb_cfg = firebase_config if firebase_config is not None else load_firebase_runtime_config(load_config().root_dir)
    app.state.firebase_config = fb_cfg
    enforce_revoked = os.getenv("ENFORCE_REVOKED_TOKEN_CHECK", "").strip().lower() in {"1", "true", "yes"}

    @app.exception_handler(HTTPException)
    async def _http_exc_handler(request: Request, exc: HTTPException):
        req_id = _CURRENT_REQUEST_ID.get() or uuid.uuid4().hex[:12]
        hdrs = dict(exc.headers or {})
        hdrs["X-Request-ID"] = req_id
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "request_id": req_id},
            headers=hdrs,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_exc_handler(request: Request, exc: RequestValidationError):
        req_id = _CURRENT_REQUEST_ID.get() or uuid.uuid4().hex[:12]
        detail_str = str(exc.errors())[:400]
        _record_error_event(
            "WARNING",
            "Request validation failed",
            event="validation_error",
            request_id=req_id,
            method=request.method,
            path=request.url.path,
            status_code=422,
            error_type="RequestValidationError",
            auth_error_detail=detail_str,
        )
        return JSONResponse(
            status_code=422,
            content={"detail": exc.errors(), "request_id": req_id},
            headers={"X-Request-ID": req_id},
        )

    @app.exception_handler(Exception)
    async def _unhandled_exc_handler(request: Request, exc: Exception):
        req_id = _CURRENT_REQUEST_ID.get() or uuid.uuid4().hex[:12]
        tb = traceback.format_exc()[-4000:]
        _record_error_event(
            "ERROR",
            f"Unhandled server exception: {type(exc).__name__}",
            event="unhandled_exception",
            request_id=req_id,
            method=request.method,
            path=request.url.path,
            query=str(request.url.query)[:200] or None,
            status_code=500,
            error_type=type(exc).__name__,
            auth_error_detail=str(exc)[:300],
            user_uid=(_CURRENT_AUTH_USER.get().uid if _CURRENT_AUTH_USER.get() else None),
            traceback=tb,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Check server logs with request_id.", "request_id": req_id},
            headers={"X-Request-ID": req_id},
        )

    @app.middleware("http")
    async def _auth_context_middleware(request: Request, call_next):
        raw_req_id = str(request.headers.get("x-request-id") or "").strip()
        req_id = re.sub(r"[^A-Za-z0-9._-]", "", raw_req_id)[:48] or uuid.uuid4().hex[:12]
        t0 = time.monotonic()
        tok_req = _CURRENT_REQUEST_ID.set(req_id)
        tok_fb = _CURRENT_FB_CFG.set(fb_cfg)
        tok_client = _CURRENT_FS_CLIENT.set(firestore_client)
        tok_user = None
        tok_err = None
        tok_err_code = None
        tok_err_detail = None
        auth_user: AuthUser | None = None
        auth_err = False
        auth_err_code: str | None = None
        auth_err_detail: str | None = None
        has_auth_hdr = bool(request.headers.get("authorization"))
        try:
            if fb_cfg.enabled:
                auth_header = request.headers.get("authorization")
                if auth_header:
                    res_auth = verify_bearer_token_detailed(
                        auth_header,
                        fb_cfg,
                        verifier=token_verifier,
                        check_revoked=(enforce_revoked and request.url.path in {"/api/refresh", "/api/backtest/run"}),
                    )
                    auth_user = res_auth.user
                    if auth_user is None:
                        auth_err = True
                        auth_err_code = res_auth.error_code
                        auth_err_detail = res_auth.error_detail
                else:
                    auth_err_code = "missing_header"
            tok_user = _CURRENT_AUTH_USER.set(auth_user)
            tok_err = _AUTH_TOKEN_ERROR.set(auth_err)
            tok_err_code = _AUTH_ERROR_CODE.set(auth_err_code)
            tok_err_detail = _AUTH_ERROR_DETAIL.set(auth_err_detail)
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            if response.status_code >= 400:
                dur_ms = round((time.monotonic() - t0) * 1000.0, 1)
                _record_error_event(
                    "ERROR" if response.status_code >= 500 else "WARNING",
                    f"HTTP {response.status_code} on {request.method} {request.url.path}",
                    event="http_error",
                    request_id=req_id,
                    method=request.method,
                    path=request.url.path,
                    query=str(request.url.query)[:200] or None,
                    status_code=response.status_code,
                    duration_ms=dur_ms,
                    auth_error_code=auth_err_code if response.status_code in {401, 403} else None,
                    auth_error_detail=auth_err_detail if response.status_code == 401 else None,
                    has_auth_header=has_auth_hdr if response.status_code in {401, 403} else None,
                    user_uid=(auth_user.uid if auth_user else None),
                )
            return response
        finally:
            if tok_err_detail is not None:
                _AUTH_ERROR_DETAIL.reset(tok_err_detail)
            if tok_err_code is not None:
                _AUTH_ERROR_CODE.reset(tok_err_code)
            if tok_err is not None:
                _AUTH_TOKEN_ERROR.reset(tok_err)
            if tok_user is not None:
                _CURRENT_AUTH_USER.reset(tok_user)
            _CURRENT_FS_CLIENT.reset(tok_client)
            _CURRENT_FB_CFG.reset(tok_fb)
            _CURRENT_REQUEST_ID.reset(tok_req)

    def _require_auth_user(require_admin: bool = False) -> AuthUser | None:
        if not fb_cfg.enabled:
            return None
        user = _CURRENT_AUTH_USER.get()
        req_id = _CURRENT_REQUEST_ID.get() or None
        if user is None:
            err_code = _AUTH_ERROR_CODE.get() or ("token_invalid" if _AUTH_TOKEN_ERROR.get() else "missing_header")
            err_detail = _AUTH_ERROR_DETAIL.get()
            detail = (
                "Your sign-in session expired or is invalid. Please sign in with Google again."
                if _AUTH_TOKEN_ERROR.get()
                else "Sign in with Google to save changes."
            )
            _SERVER_LOGGER.warning(
                "Authorization denied (401)",
                extra={
                    "event": "auth_denied",
                    "request_id": req_id,
                    "auth_error_code": err_code,
                    "auth_error_detail": err_detail,
                },
            )
            raise HTTPException(status_code=401, detail=detail)
        if require_admin and not is_admin_user(user, fb_cfg):
            _SERVER_LOGGER.warning(
                "Admin access forbidden (403)",
                extra={
                    "event": "auth_forbidden",
                    "request_id": req_id,
                    "user_uid": user.uid,
                    "user_email": user.email,
                    "email_verified": user.email_verified,
                    "admin_emails_configured": bool(fb_cfg.admin_emails),
                },
            )
            raise HTTPException(status_code=403, detail="Admin Google account required for this action.")
        return user

    @app.get("/api/debug/errors")
    def api_debug_errors(limit: int = Query(default=50, ge=1, le=100)):
        _require_auth_user(require_admin=True)
        with _RECENT_ERRORS_LOCK:
            items = list(reversed(list(_RECENT_ERRORS)))[:limit]
        return _sanitize({"count": len(items), "errors": items})

    @app.get("/api/auth/config")
    def api_auth_config():
        return _sanitize(
            {
                "enabled": fb_cfg.enabled,
                "firebaseConfig": fb_cfg.client_config if fb_cfg.enabled else None,
            }
        )

    @app.get("/static/plotly.min.js")
    def serve_plotly_js():
        try:
            import plotly

            p = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
            if p.exists():
                return FileResponse(p, media_type="application/javascript")
        except Exception:
            pass
        return RedirectResponse(url=PLOTLY_CDN_URL, status_code=302)

    @app.get("/static/assets/logos/{team}.png")
    def serve_team_logo(team: str):
        code = str(team or "").strip().lower()
        if not re.fullmatch(r"[a-z]{2,4}", code):
            raise HTTPException(status_code=404, detail="Invalid team code.")
        logo_path = STATIC_DIR / "assets" / "logos" / f"{code}.png"
        if logo_path.exists():
            return FileResponse(
                logo_path,
                media_type="image/png",
                headers={"Cache-Control": "public, max-age=604800, immutable"},
            )
        raise HTTPException(status_code=404, detail="Team logo not found.")

    @app.get("/static/assets/players/{player_id}.webp")
    def serve_player_portrait(player_id: str):
        import io
        import urllib.error
        import urllib.request

        pid = str(player_id or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", pid):
            raise HTTPException(status_code=404, detail="Invalid player ID.")
        bundled = STATIC_DIR / "assets" / "players" / f"{pid}.webp"
        if bundled.exists():
            return FileResponse(
                bundled,
                media_type="image/webp",
                headers={"Cache-Control": "public, max-age=604800, immutable"},
            )
        cache_dir = load_config().cache_dir / "assets" / "players"
        cached_webp = cache_dir / f"{pid}.webp"
        if cached_webp.exists():
            return FileResponse(
                cached_webp,
                media_type="image/webp",
                headers={"Cache-Control": "public, max-age=86400"},
            )
        url = f"https://sleepercdn.com/content/nba/players/{pid}.jpg"
        req = urllib.request.Request(url, headers={"User-Agent": "sleeper-nba-lockin/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                if resp.status != 200:
                    raise HTTPException(status_code=404, detail="Portrait not found.")
                raw = resp.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
            raise HTTPException(status_code=404, detail="Portrait not available.")
        try:
            from PIL import Image

            with Image.open(io.BytesIO(raw)) as im:
                rgba = im.convert("RGBA") if im.mode != "RGBA" else im
                buf = io.BytesIO()
                rgba.save(buf, format="WEBP", quality=82, method=6)
                webp_bytes = buf.getvalue()
            cache_dir.mkdir(parents=True, exist_ok=True)
            cached_webp.write_bytes(webp_bytes)
            return Response(
                content=webp_bytes,
                media_type="image/webp",
                headers={"Cache-Control": "public, max-age=86400"},
            )
        except Exception:
            media = "image/png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
            return Response(
                content=raw,
                media_type=media,
                headers={"Cache-Control": "public, max-age=3600"},
            )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        idx = STATIC_DIR / "index.html"
        if not idx.exists():
            raise HTTPException(status_code=404, detail="Frontend assets missing.")
        return FileResponse(idx)

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
            '<circle cx="32" cy="32" r="28" fill="#f97316" stroke="#1e293b" stroke-width="4"/>'
            '<path d="M4 32h56M32 4v56M12 12c10 10 10 30 0 40M52 12c-10 10-10 30 0 40" '
            'fill="none" stroke="#1e293b" stroke-width="3.5"/>'
            "</svg>"
        )
        return Response(
            content=svg,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/health")
    def health():
        cfg = load_config()
        return _sanitize(
            {
                "status": "ok",
                "model_ready": cfg.model_path.exists(),
                "version": "v6",
            }
        )

    @app.get("/api/sleeper/leagues")
    def api_sleeper_leagues(
        username: str = Query(...),
        season: str | None = Query(default=None),
    ):
        u = str(username or "").strip()
        if not u or len(u) > 64:
            raise HTTPException(status_code=400, detail="Enter a valid Sleeper username.")
        cfg = load_config()
        try:
            payload = _cached(
                ("sleeper_user_leagues", u.lower(), str(season or "").strip()),
                300.0,
                lambda: SleeperClient(cache_dir=cfg.cache_dir).get_user_nba_leagues(u, season=season),
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Unable to look up Sleeper leagues: {exc}") from exc
        return _sanitize(payload)

    @app.get("/api/bootstrap")
    def bootstrap(
        league_id: str | None = Query(default=None),
        week: int | None = Query(default=None),
        user: str | None = Query(default=None),
    ):
        cfg = _get_cfg(league_id, user)
        wk_key = week if week and week > 0 else None
        user_key = str(user or cfg.username or "").strip().lower()

        def _build_bootstrap() -> dict[str, Any]:
            snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, week)
            teams_sorted = sorted(
                snap.teams.values(),
                key=lambda t: (-t.wins, t.losses, -t.fpts, t.display_name),
            )
            teams_out = [
                {
                    "roster_id": t.roster_id,
                    "display_name": t.display_name,
                    "wins": t.wins,
                    "losses": t.losses,
                    "points_for": round(float(t.fpts), 1),
                }
                for t in teams_sorted
            ]
            my_team = _resolve_team(snap, user or cfg.username)
            opp_team = snap.find_opponent(my_team.roster_id)
            live_wk = int(getattr(snap, "live_week", snap.week) or snap.week)
            wk_start, wk_end = get_week_date_bounds(snap.season_start_date, snap.week)
            max_week = max(24, int(snap.playoff_week_start) + 2, live_wk, int(snap.week))
            weeks = []
            for w in range(1, max_week + 1):
                ws, we = get_week_date_bounds(snap.season_start_date, w)
                weeks.append(
                    {
                        "week": w,
                        "start": ws,
                        "end": we,
                        "is_live": w == live_wk,
                        "is_playoff": w >= snap.playoff_week_start,
                    }
                )
            return _sanitize(
                {
                    "league_id": snap.league_id,
                    "league_name": snap.league_name,
                    "season": snap.season,
                    "week": snap.week,
                    "live_week": live_wk,
                    "week_start": wk_start,
                    "week_end": wk_end,
                    "is_live_week": snap.week == live_wk,
                    "weeks": weeks,
                    "num_teams": snap.num_teams,
                    "playoff_week_start": snap.playoff_week_start,
                    "playoff_teams": snap.playoff_teams,
                    "teams": teams_out,
                    "selected_user": my_team.display_name,
                    "my_team": {
                        "roster_id": my_team.roster_id,
                        "display_name": my_team.display_name,
                        "wins": my_team.wins,
                        "losses": my_team.losses,
                        "points_for": round(float(my_team.fpts), 1),
                    },
                    "opponent": {
                        "roster_id": opp_team.roster_id,
                        "display_name": opp_team.display_name,
                        "wins": opp_team.wins,
                        "losses": opp_team.losses,
                        "points_for": round(float(opp_team.fpts), 1),
                    }
                    if opp_team
                    else None,
                    "model_ready": cfg.model_path.exists(),
                    "sim_config": _sim_config_payload(cfg),
                }
            )

        warm_store = _get_warm_cache_store(cfg)
        payload, cache_meta = _cached_swr(
            ("bootstrap_resp", cfg.league_id, wk_key, user_key, id(_load_snapshot_bundles)),
            300.0,
            86400.0,
            _build_bootstrap,
            persistent_store=None if os.getenv("PYTEST_CURRENT_TEST") else warm_store,
            persistent_id=f"bootstrap__{cfg.league_id}_{wk_key or 'live'}_{user_key}",
        )
        return {**payload, "cache_meta": cache_meta}

    @app.get("/api/locks")
    def api_locks_get(
        league_id: str | None = Query(default=None, max_length=64, pattern=_LEAGUE_ID_PATTERN),
        week: int | None = Query(default=None, ge=1, le=30),
    ):
        if fb_cfg.enabled and _AUTH_TOKEN_ERROR.get():
            raise HTTPException(
                status_code=401,
                detail="Your sign-in session expired or is invalid. Please sign in with Google again.",
            )
        cfg = _get_cfg(league_id)
        snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, week)
        store = _get_lock_store(cfg)
        locks_by_roster = store.get_week_locks(snap.league_id, snap.season, snap.week)
        lock_entries_by_roster = store.get_week_lock_entries(snap.league_id, snap.season, snap.week)
        return _sanitize(
            {
                "league_id": snap.league_id,
                "season": snap.season,
                "week": snap.week,
                "locks_by_roster": locks_by_roster,
                "lock_entries_by_roster": lock_entries_by_roster,
            }
        )

    @app.put("/api/locks")
    def api_locks_put(req: LockUpdateRequest):
        _require_auth_user()
        cfg = _get_cfg(req.league_id)
        snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, req.week)
        store = _get_lock_store(cfg)
        try:
            locks_by_roster = store.set_player_lock(
                snap.league_id,
                snap.season,
                snap.week,
                req.roster_id,
                req.player_id,
                req.locked,
                slot=req.slot,
                score=req.score,
                game_label=req.game_label,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        lock_entries_by_roster = store.get_week_lock_entries(snap.league_id, snap.season, snap.week)
        _invalidate_prefix("matchup_obj")
        _invalidate_prefix("matchup_resp")
        _invalidate_prefix("league_matchups")
        _invalidate_prefix("waivers")
        _invalidate_prefix("guide")
        return _sanitize(
            {
                "league_id": snap.league_id,
                "season": snap.season,
                "week": snap.week,
                "locks_by_roster": locks_by_roster,
                "lock_entries_by_roster": lock_entries_by_roster,
            }
        )

    @app.put("/api/locks/batch")
    def api_locks_batch(req: LockBatchRequest):
        _require_auth_user()
        cfg = _get_cfg(req.league_id)
        snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, req.week)
        store = _get_lock_store(cfg)
        items = [
            {
                "player_id": x.player_id,
                "locked": x.locked,
                "slot": x.slot,
                "score": x.score,
                "game_label": x.game_label,
            }
            for x in req.locks
        ]
        try:
            locks_by_roster = store.set_roster_locks_batch(
                snap.league_id,
                snap.season,
                snap.week,
                req.roster_id,
                items,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        lock_entries_by_roster = store.get_week_lock_entries(snap.league_id, snap.season, snap.week)
        _invalidate_prefix("matchup_obj")
        _invalidate_prefix("matchup_resp")
        _invalidate_prefix("league_matchups")
        _invalidate_prefix("waivers")
        _invalidate_prefix("guide")
        return _sanitize(
            {
                "league_id": snap.league_id,
                "season": snap.season,
                "week": snap.week,
                "locks_by_roster": locks_by_roster,
                "lock_entries_by_roster": lock_entries_by_roster,
            }
        )

    @app.delete("/api/locks")
    def api_locks_delete(
        league_id: str | None = Query(default=None, max_length=64, pattern=_LEAGUE_ID_PATTERN),
        week: int | None = Query(default=None, ge=1, le=30),
        roster_id: int | None = Query(default=None, ge=1, le=64),
    ):
        _require_auth_user()
        cfg = _get_cfg(league_id)
        snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, week)
        store = _get_lock_store(cfg)
        try:
            locks_by_roster = store.clear_roster_locks(
                snap.league_id,
                snap.season,
                snap.week,
                roster_id=roster_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        lock_entries_by_roster = store.get_week_lock_entries(snap.league_id, snap.season, snap.week)
        _invalidate_prefix("matchup_obj")
        _invalidate_prefix("matchup_resp")
        _invalidate_prefix("league_matchups")
        _invalidate_prefix("waivers")
        _invalidate_prefix("guide")
        return _sanitize(
            {
                "league_id": snap.league_id,
                "season": snap.season,
                "week": snap.week,
                "locks_by_roster": locks_by_roster,
                "lock_entries_by_roster": lock_entries_by_roster,
            }
        )

    def _matchup_lock_fp(store: LockStateStore, snap: Any, my_team: Any, opp_team: Any) -> str:
        ml = store.get_roster_locks(snap.league_id, snap.season, snap.week, my_team.roster_id)
        ol = store.get_roster_locks(snap.league_id, snap.season, snap.week, opp_team.roster_id) if opp_team else {}
        ms = store.get_roster_locked_slots(snap.league_id, snap.season, snap.week, my_team.roster_id)
        os_ = store.get_roster_locked_slots(snap.league_id, snap.season, snap.week, opp_team.roster_id) if opp_team else {}
        msc = store.get_roster_locked_scores(snap.league_id, snap.season, snap.week, my_team.roster_id)
        osc = store.get_roster_locked_scores(snap.league_id, snap.season, snap.week, opp_team.roster_id) if opp_team else {}
        mlb = store.get_roster_locked_game_labels(snap.league_id, snap.season, snap.week, my_team.roster_id)
        olb = store.get_roster_locked_game_labels(snap.league_id, snap.season, snap.week, opp_team.roster_id) if opp_team else {}
        return json.dumps(
            {"ml": ml, "ol": ol, "ms": ms, "os": os_, "msc": msc, "osc": osc, "mlb": mlb, "olb": olb},
            sort_keys=True,
        )

    def _build_matchup_response_dict(
        *,
        cfg: SuiteConfig,
        snap: Any,
        my_team: Any,
        opp_team: Any,
        matchup: dict[str, Any],
        my_locks_eff: dict[str, bool],
        opp_locks_eff: dict[str, bool],
        my_slots_eff: dict[str, str],
        opp_slots_eff: dict[str, str],
        req: MatchupRequest,
    ) -> dict[str, Any]:
        store = _get_lock_store(cfg)
        disk_my_locks = store.get_roster_locks(snap.league_id, snap.season, snap.week, my_team.roster_id)
        disk_opp_locks = (
            store.get_roster_locks(snap.league_id, snap.season, snap.week, opp_team.roster_id)
            if opp_team
            else {}
        )
        disk_my_slots = store.get_roster_locked_slots(snap.league_id, snap.season, snap.week, my_team.roster_id)
        disk_opp_slots = (
            store.get_roster_locked_slots(snap.league_id, snap.season, snap.week, opp_team.roster_id)
            if opp_team
            else {}
        )
        disk_my_scores = store.get_roster_locked_scores(snap.league_id, snap.season, snap.week, my_team.roster_id)
        disk_opp_scores = (
            store.get_roster_locked_scores(snap.league_id, snap.season, snap.week, opp_team.roster_id)
            if opp_team
            else {}
        )
        disk_my_labels = store.get_roster_locked_game_labels(snap.league_id, snap.season, snap.week, my_team.roster_id)
        disk_opp_labels = (
            store.get_roster_locked_game_labels(snap.league_id, snap.season, snap.week, opp_team.roster_id)
            if opp_team
            else {}
        )

        my_scores_eff = (
            {str(k): float(v) for k, v in req.locked_scores.items() if v is not None}
            if req.locked_scores is not None
            else dict(disk_my_scores)
        )
        opp_scores_eff = (
            {str(k): float(v) for k, v in req.opp_locked_scores.items() if v is not None}
            if req.opp_locked_scores is not None
            else dict(disk_opp_scores)
        )
        my_labels_eff = (
            {str(k): str(v).strip() for k, v in req.locked_game_labels.items() if v is not None and str(v).strip()}
            if req.locked_game_labels is not None
            else dict(disk_my_labels)
        )
        opp_labels_eff = (
            {str(k): str(v).strip() for k, v in req.opp_locked_game_labels.items() if v is not None and str(v).strip()}
            if req.opp_locked_game_labels is not None
            else dict(disk_opp_labels)
        )

        my_res = matchup["my"]
        opp_res = matchup["opp"]
        wp, wp_low, wp_high, margin_mean, margin_sd = _resolve_matchup_odds(matchup)

        is_sim = bool(req.simulate)
        my_sim_mod: dict[str, str] = {}
        opp_sim_mod: dict[str, str] = {}
        simulation_delta: dict[str, Any] | None = None
        if is_sim:
            my_changes, my_sim_mod = _diff_lock_states(
                my_locks_eff, my_slots_eff, my_scores_eff, my_labels_eff,
                disk_my_locks, disk_my_slots, disk_my_scores, disk_my_labels,
                my_res, snap, "my", my_team.roster_id,
            )
            opp_changes, opp_sim_mod = (
                _diff_lock_states(
                    opp_locks_eff, opp_slots_eff, opp_scores_eff, opp_labels_eff,
                    disk_opp_locks, disk_opp_slots, disk_opp_scores, disk_opp_labels,
                    opp_res, snap, "opp", opp_team.roster_id,
                )
                if opp_team
                else ([], {})
            )
            all_changes = my_changes + opp_changes
            if all_changes:
                _, _, _, _, base_matchup, _, _, _, _ = _compute_matchup_object(
                    cfg, req.week, req.user, slot_sims=req.slot_sims
                )
            else:
                base_matchup = matchup

            base_my_res = base_matchup["my"]
            base_opp_res = base_matchup["opp"]
            b_wp, b_wp_low, b_wp_high, b_margin, b_margin_sd = _resolve_matchup_odds(base_matchup)

            my_ev_b = round(float(base_my_res["mean"]), 1)
            my_ev_a = round(float(my_res["mean"]), 1)
            my_sd_b = round(float(base_my_res["sd"]), 1)
            my_sd_a = round(float(my_res["sd"]), 1)
            my_p10_b = round(float(base_my_res["p10"]), 1)
            my_p10_a = round(float(my_res["p10"]), 1)
            my_p90_b = round(float(base_my_res["p90"]), 1)
            my_p90_a = round(float(my_res["p90"]), 1)

            if opp_res and base_opp_res:
                opp_ev_b = round(float(base_opp_res["mean"]), 1)
                opp_ev_a = round(float(opp_res["mean"]), 1)
                opp_ev_d: float | None = round(opp_ev_a - opp_ev_b, 1)
                opp_sd_b = round(float(base_opp_res["sd"]), 1)
                opp_sd_a = round(float(opp_res["sd"]), 1)
                opp_sd_d: float | None = round(opp_sd_a - opp_sd_b, 1)
                opp_p10_b = round(float(base_opp_res["p10"]), 1)
                opp_p10_a = round(float(opp_res["p10"]), 1)
                opp_p10_d: float | None = round(opp_p10_a - opp_p10_b, 1)
                opp_p90_b = round(float(base_opp_res["p90"]), 1)
                opp_p90_a = round(float(opp_res["p90"]), 1)
                opp_p90_d: float | None = round(opp_p90_a - opp_p90_b, 1)
            else:
                opp_ev_b = opp_ev_a = opp_ev_d = None
                opp_sd_b = opp_sd_a = opp_sd_d = None
                opp_p10_b = opp_p10_a = opp_p10_d = None
                opp_p90_b = opp_p90_a = opp_p90_d = None

            m_b = round(float(b_margin), 1) if b_margin is not None else None
            m_a = round(float(margin_mean), 1) if margin_mean is not None else None
            m_d = round(m_a - m_b, 1) if (m_a is not None and m_b is not None) else None
            msd_b = round(float(b_margin_sd), 1) if b_margin_sd is not None else None
            msd_a = round(float(margin_sd), 1) if margin_sd is not None else None
            msd_d = round(msd_a - msd_b, 1) if (msd_a is not None and msd_b is not None) else None
            wp_d_pct = (
                round((float(wp) - float(b_wp)) * 100.0, 1)
                if (wp is not None and b_wp is not None)
                else None
            )

            simulation_delta = {
                "has_changes": bool(all_changes),
                "n_changes": len(all_changes),
                "n_my_changes": len(my_changes),
                "n_opp_changes": len(opp_changes),
                "win_prob_before": b_wp,
                "win_prob_after": wp,
                "win_prob_delta_pct": wp_d_pct,
                "win_prob_low_before": b_wp_low,
                "win_prob_high_before": b_wp_high,
                "win_prob_low_after": wp_low,
                "win_prob_high_after": wp_high,
                "my_ev_before": my_ev_b,
                "my_ev_after": my_ev_a,
                "my_ev_delta": round(my_ev_a - my_ev_b, 1),
                "my_sd_before": my_sd_b,
                "my_sd_after": my_sd_a,
                "my_sd_delta": round(my_sd_a - my_sd_b, 1),
                "my_p10_before": my_p10_b,
                "my_p10_after": my_p10_a,
                "my_p10_delta": round(my_p10_a - my_p10_b, 1),
                "my_p90_before": my_p90_b,
                "my_p90_after": my_p90_a,
                "my_p90_delta": round(my_p90_a - my_p90_b, 1),
                "opp_ev_before": opp_ev_b,
                "opp_ev_after": opp_ev_a,
                "opp_ev_delta": opp_ev_d,
                "opp_sd_before": opp_sd_b,
                "opp_sd_after": opp_sd_a,
                "opp_sd_delta": opp_sd_d,
                "opp_p10_before": opp_p10_b,
                "opp_p10_after": opp_p10_a,
                "opp_p10_delta": opp_p10_d,
                "opp_p90_before": opp_p90_b,
                "opp_p90_after": opp_p90_a,
                "opp_p90_delta": opp_p90_d,
                "margin_before": m_b,
                "margin_after": m_a,
                "margin_delta": m_d,
                "margin_sd_before": msd_b,
                "margin_sd_after": msd_a,
                "margin_sd_delta": msd_d,
                "changes": all_changes,
            }

        decisions_out = []
        for d in matchup["decisions"]:
            pid = str(d["player_id"])
            exp = _explain_decision(d, wp)
            decisions_out.append(
                {
                    **d,
                    "locked": bool(my_locks_eff.get(pid) is True),
                    "locked_slot": str(my_slots_eff.get(pid, "") or ""),
                    "tone": exp["tone"],
                    "pill": exp["pill"],
                    "why_html": exp["why_html"],
                    "win_prob_delta_pct": round(float(d["win_prob_delta"] * 100.0), 1)
                    if d.get("win_prob_delta") is not None
                    else None,
                    "standalone_win_prob_delta_pct": round(float(d["standalone_win_prob_delta"] * 100.0), 1)
                    if d.get("standalone_win_prob_delta") is not None
                    else None,
                }
            )
        decisions_by_pid = {str(d["player_id"]): d for d in decisions_out}

        def _build_lock_rows(
            res_obj: dict | None,
            team_obj: Any,
            saved_map: dict[str, bool],
            saved_slots_map: dict[str, str],
            saved_scores_map: dict[str, float],
            saved_labels_map: dict[str, str],
            is_mine: bool,
            sim_mod_map: dict[str, str] | None = None,
            include_all_roster: bool = False,
        ) -> list[dict]:
            if not res_obj:
                return []
            starter_set = set(res_obj["starter_ids"])
            if include_all_roster:
                ordered_pids = list(
                    dict.fromkeys(
                        list(res_obj["starter_ids"])
                        + list(res_obj["bench_ids"])
                        + [
                            pid
                            for pid in (getattr(team_obj, "reserve", None) or [])
                            if pid in res_obj["plans"]
                        ]
                    )
                )
            else:
                ordered_pids = list(
                    dict.fromkeys(
                        list(res_obj["starter_ids"])
                        + [
                            pid
                            for pid in res_obj["bench_ids"]
                            if res_obj["plans"][pid].sleeper_score > 0 or bool(saved_map.get(pid) is True)
                        ]
                    )
                )
            pass_draws_map = res_obj.get("open_pass_draws") or {}
            pass_ev_map = res_obj.get("open_pass_ev") or {}
            pass_stats_map = res_obj.get("open_pass_stats") or {}
            rows_out: list[dict] = []
            for pid in ordered_pids:
                p = res_obj["plans"][pid]
                pass_ev_val: float | None = None
                pass_range_str: str | None = None
                pass_p50_val: float | None = None
                prob_beat_current_pct: float | None = None
                if p.status == "PLAYED_OPEN":
                    pstat = pass_stats_map.get(pid)
                    if isinstance(pstat, dict):
                        pass_ev_val = pstat.get("pass_ev")
                        pass_range_str = pstat.get("pass_ev_range")
                        pass_p50_val = pstat.get("pass_p50")
                        prob_beat_current_pct = pstat.get("prob_beat_current_pct")
                    elif pid in pass_draws_map:
                        try:
                            pd_arr = np.asarray(pass_draws_map[pid], dtype=float)
                            if pd_arr.size > 0:
                                pass_ev_val = round(float(pass_ev_map.get(pid, float(np.mean(pd_arr)))), 1)
                                pass_p10 = int(round(float(np.percentile(pd_arr, 10))))
                                pass_p50_val = round(float(np.percentile(pd_arr, 50)), 1)
                                pass_p90 = int(round(float(np.percentile(pd_arr, 90))))
                                pass_range_str = f"{pass_p10}–{pass_p90}"
                                prob_beat_current_pct = round(
                                    float(np.clip(np.mean(pd_arr > float(p.sleeper_score)), 0.0, 1.0)) * 100.0,
                                    1,
                                )
                        except Exception:
                            pass
                d = decisions_by_pid.get(pid) if is_mine else None
                final_locked = p.status == "FINAL"
                detected_earlier = p.status == "LOCKED_EARLIER"
                auto_locked = final_locked
                saved_locked = bool(saved_map.get(pid) is True)
                is_locked = bool(final_locked or detected_earlier or saved_locked)
                sim_action = (sim_mod_map or {}).get(pid)
                sim_modified = bool(sim_action)
                if sim_modified:
                    lock_source = "SIM" if saved_locked else "SIM UNLOCK"
                elif final_locked or detected_earlier:
                    lock_source = "AUTO"
                elif saved_locked:
                    lock_source = "SAVED"
                elif not p.can_lock_prior:
                    lock_source = "NEW ADD" if (p.lock_ineligible_reason and "New Pickup" in p.lock_ineligible_reason) else "BENCH"
                elif p.status == "WEEK_DONE":
                    lock_source = "DONE"
                elif p.status == "OUT":
                    lock_source = "OUT"
                elif p.status == "PLAYED_OPEN":
                    lock_source = "OPEN"
                else:
                    lock_source = "UPCOMING"

                next_g0 = p.remaining_games[0] if p.remaining_games else None
                if not p.can_lock_prior and not saved_locked:
                    cur_val = None
                else:
                    has_score = (p.sleeper_score > 0) or (p.status in {"PLAYED_OPEN", "LOCKED_USER", "LOCKED_EARLIER", "WEEK_DONE", "FINAL"})
                    cur_val = round(float(p.sleeper_score), 1) if has_score else None
                rec_val = (
                    d["recommendation"]
                    if d
                    else ("LOCKED" if is_locked else p.recommendation)
                )
                best_lock_slot = d.get("best_lock_slot") if d else None
                call_display = (
                    f"LOCK → {best_lock_slot}"
                    if (rec_val == "LOCK" and best_lock_slot)
                    else rec_val
                )
                call_tooltip = _format_slot_tooltip(d) if d else None
                elig_slots = eligible_slots_for_player(p.positions, snap.roster_positions)
                sched_meta = _player_schedule_metrics(p, is_locked)

                raw_sleeper_pts = float(team_obj.players_points.get(pid, 0.0)) if team_obj else 0.0
                played_games = list(getattr(p, "played_games", None) or [])
                game_options: list[dict[str, str]] = []
                if p.can_lock_prior or saved_locked:
                    for g in played_games:
                        gf = float(g.get("fpts", 0.0))
                        gl = str(g.get("label", ""))
                        game_options.append(
                            {"value": f"{gf:.1f}|{gl}", "label": f"{gl} ({gf:.1f})"}
                        )

                locked_score_val = saved_scores_map.get(pid) if saved_locked else None
                locked_label_val = saved_labels_map.get(pid, "") if saved_locked else ""
                lock_game_val = ""
                if locked_score_val is not None:
                    matched_opt = next(
                        (
                            o
                            for o in game_options
                            if o["value"] != "__CUSTOM__"
                            and locked_label_val
                            and locked_label_val in o["value"]
                            and abs(float(o["value"].split("|", 1)[0]) - float(locked_score_val)) <= 0.15
                        ),
                        None,
                    )
                    if matched_opt is None:
                        matched_opt = next(
                            (
                                o
                                for o in game_options
                                if o["value"] != "__CUSTOM__"
                                and abs(float(o["value"].split("|", 1)[0]) - float(locked_score_val)) <= 0.15
                            ),
                            None,
                        )
                    if matched_opt is not None:
                        lock_game_val = matched_opt["value"]
                    else:
                        lbl_show = locked_label_val or "Earlier Game"
                        custom_val = f"{float(locked_score_val):.1f}|{lbl_show}"
                        game_options.insert(0, {"value": custom_val, "label": f"{lbl_show} ({float(locked_score_val):.1f})"})
                        lock_game_val = custom_val

                if (p.can_lock_prior or saved_locked) and (played_games or raw_sleeper_pts > 0.0 or saved_locked):
                    game_options.append({"value": "__CUSTOM__", "label": "Custom FPTS..."})
                latest_game_pts = (
                    float(p.sleeper_score)
                    if not saved_locked
                    else (float(played_games[-1]["fpts"]) if played_games else raw_sleeper_pts)
                )
                lock_game_auto_label = (
                    f"Latest ({latest_game_pts:.1f})"
                    if (latest_game_pts > 0.0 and (p.can_lock_prior or saved_locked))
                    else "—"
                )

                rows_out.append(
                    {
                        "player_id": pid,
                        "slot": p.slot,
                        "sleeper_slot": p.sleeper_slot,
                        "eligible_slots": elig_slots,
                        "locked_slot": str(saved_slots_map.get(pid, "") or ""),
                        "played_games": played_games,
                        "game_options": game_options,
                        "locked_score": round(float(locked_score_val), 1) if locked_score_val is not None else None,
                        "locked_game_label": locked_label_val,
                        "lock_game_value": lock_game_val,
                        "lock_game_auto_label": lock_game_auto_label,
                        "can_lock_prior": p.can_lock_prior,
                        "lock_ineligible_reason": p.lock_ineligible_reason,
                        "player_name": p.player_name,
                        "team": p.team,
                        "injury": p.injury_status or "Healthy",
                        "status": p.status,
                        "locked": is_locked,
                        "auto_locked": auto_locked,
                        "detected_earlier_lock": detected_earlier,
                        "saved_locked": saved_locked,
                        "lock_source": lock_source,
                        "sim_modified": sim_modified,
                        "sim_action": sim_action,
                        "current_score": cur_val,
                        "next_game": d["next_game"] if d else (next_g0["label"] if next_g0 else ("Done (Swappable)" if p.status == "WEEK_DONE" else "Week Complete")),
                        "next_pred": round(float(d["next_pred"]), 1) if d else (round(float(next_g0["mu"]), 1) if next_g0 else None),
                        "ev_cutoff": round(float(d["ev_cutoff"]), 1) if d else (round(float(p.ev_cutoff_next), 1) if p.ev_cutoff_next is not None else None),
                        "win_opt_cutoff": round(float(d["win_opt_cutoff"]), 1) if (d and d.get("win_opt_cutoff") is not None) else None,
                        "recommendation": rec_val,
                        "call_display": call_display,
                        "call_tooltip": call_tooltip,
                        "best_lock_slot": best_lock_slot,
                        "slot_posture_label": d.get("slot_posture_label") if d else None,
                        "slot_reason": d.get("slot_reason") if d else None,
                        "slot_options": d.get("slot_options") if d else [],
                        "win_prob_delta_pct": d["win_prob_delta_pct"] if d else None,
                        "ev_total": round(float(p.ev_total), 1),
                        "ev_range": sched_meta["ev_range"],
                        "pass_ev": pass_ev_val,
                        "pass_ev_range": pass_range_str,
                        "pass_p50": pass_p50_val,
                        "prob_beat_current_pct": prob_beat_current_pct,
                        "rem_schedule": sched_meta["rem_schedule"],
                        "rem_schedule_tooltip": sched_meta["rem_schedule_tooltip"],
                        "rem_games_detail": sched_meta["rem_games_detail"],
                        "next_min": round(float(d["next_min"]), 1) if d else (round(float(next_g0["pred_minutes"]), 1) if next_g0 else None),
                        "vegas_total": round(float(d["vegas_total"]), 1) if d else (round(float(next_g0["vegas_total"]), 1) if next_g0 else None),
                        "rem_games": len(p.remaining_games),
                        "player_age": round(float(p.player_age), 1) if getattr(p, "player_age", None) is not None else None,
                        "avail_rate_pct": round(float(p.avail_rate) * 100.0, 0) if getattr(p, "avail_rate", None) is not None else None,
                        "next_play_prob_pct": round(float(next_g0["p_play"]) * 100.0, 0) if (next_g0 and next_g0.get("p_play") is not None) else None,
                        "early_exit_pct": round(float(p.early_exit_rate) * 100.0, 1) if getattr(p, "early_exit_rate", None) is not None else None,
                        "positions": list(p.positions),
                        "is_starter": bool(pid in starter_set),
                        "is_ir": bool(p.slot == "IR" or p.sleeper_slot == "IR"),
                        "why_html": d["why_html"] if d else "",
                        "standalone_recommendation": d.get("standalone_recommendation") if d else None,
                    }
                )
            return rows_out

        my_lock_rows = _build_lock_rows(
            my_res, my_team, my_locks_eff, my_slots_eff, my_scores_eff, my_labels_eff, is_mine=True, sim_mod_map=my_sim_mod
        )
        opp_lock_rows = _build_lock_rows(
            opp_res, opp_team, opp_locks_eff, opp_slots_eff, opp_scores_eff, opp_labels_eff, is_mine=False, sim_mod_map=opp_sim_mod
        )
        my_court_rows = _build_lock_rows(
            my_res, my_team, my_locks_eff, my_slots_eff, my_scores_eff, my_labels_eff, is_mine=True, sim_mod_map=my_sim_mod, include_all_roster=True
        )
        opp_court_rows = _build_lock_rows(
            opp_res, opp_team, opp_locks_eff, opp_slots_eff, opp_scores_eff, opp_labels_eff, is_mine=False, sim_mod_map=opp_sim_mod, include_all_roster=True
        )

        lineup_out = []
        for pid in my_res["starter_ids"] + my_res["bench_ids"]:
            p = my_res["plans"][pid]
            lineup_out.append(
                {
                    "player_id": pid,
                    "slot": p.slot,
                    "player_name": p.player_name,
                    "team": p.team,
                    "injury": p.injury_status or "Healthy",
                    "status": p.status,
                    "sleeper_score": round(float(p.sleeper_score), 1),
                    "ev_total": round(float(p.ev_total), 1),
                    "rem_games": len(p.remaining_games),
                }
            )

        return _sanitize(
            {
                "league_id": snap.league_id,
                "season": snap.season,
                "week": snap.week,
                "my_roster_id": my_team.roster_id,
                "opp_roster_id": opp_team.roster_id if opp_team else None,
                "my_saved_locks": disk_my_locks if is_sim else my_locks_eff,
                "opp_saved_locks": disk_opp_locks if is_sim else opp_locks_eff,
                "my_saved_slots": disk_my_slots if is_sim else my_slots_eff,
                "opp_saved_slots": disk_opp_slots if is_sim else opp_slots_eff,
                "my_saved_scores": disk_my_scores if is_sim else my_scores_eff,
                "opp_saved_scores": disk_opp_scores if is_sim else opp_scores_eff,
                "my_saved_game_labels": disk_my_labels if is_sim else my_labels_eff,
                "opp_saved_game_labels": disk_opp_labels if is_sim else opp_labels_eff,
                "is_simulated": is_sim,
                "simulation_delta": simulation_delta if is_sim else None,
                "my_sim_locks": my_locks_eff if is_sim else None,
                "opp_sim_locks": opp_locks_eff if is_sim else None,
                "my_sim_slots": my_slots_eff if is_sim else None,
                "opp_sim_slots": opp_slots_eff if is_sim else None,
                "my_sim_scores": my_scores_eff if is_sim else None,
                "opp_sim_scores": opp_scores_eff if is_sim else None,
                "my_sim_game_labels": my_labels_eff if is_sim else None,
                "opp_sim_game_labels": opp_labels_eff if is_sim else None,
                "win_prob": wp,
                "win_prob_low": wp_low,
                "win_prob_high": wp_high,
                "margin_mean": margin_mean,
                "margin_sd": margin_sd,
                "win_trajectory": matchup.get("win_trajectory"),
                "my": {
                    "roster_id": my_team.roster_id,
                    "display_name": my_team.display_name,
                    "wins": my_team.wins,
                    "losses": my_team.losses,
                    "mean": round(float(my_res["mean"]), 1),
                    "sd": round(float(my_res["sd"]), 1),
                    "p10": round(float(my_res["p10"]), 1),
                    "p90": round(float(my_res["p90"]), 1),
                    "draws": _sample_draws(_canonical_eval_draws(my_res)),
                },
                "opp": {
                    "roster_id": opp_team.roster_id,
                    "display_name": opp_team.display_name,
                    "wins": opp_team.wins,
                    "losses": opp_team.losses,
                    "mean": round(float(opp_res["mean"]), 1),
                    "sd": round(float(opp_res["sd"]), 1),
                    "p10": round(float(opp_res["p10"]), 1),
                    "p90": round(float(opp_res["p90"]), 1),
                    "draws": _sample_draws(_canonical_eval_draws(opp_res)),
                }
                if opp_res and opp_team
                else None,
                "decisions": decisions_out,
                "holistic_plans": matchup.get("holistic_plans", []),
                "holistic_meta": matchup.get("holistic_meta", {}),
                "my_lock_rows": my_lock_rows,
                "opp_lock_rows": opp_lock_rows,
                "my_court_rows": my_court_rows,
                "opp_court_rows": opp_court_rows,
                "today_date": str(pd.Timestamp.now(tz="America/New_York").date()),
                "lineup": lineup_out,
                "sim_config": _sim_config_payload(cfg, req.slot_sims),
            }
        )

    @app.post("/api/matchup")
    def api_matchup(req: MatchupRequest):
        cfg = _get_cfg(req.league_id, req.user)
        eff_slot_sims = _resolve_slot_sims(req.slot_sims)
        is_baseline = (
            not req.simulate
            and req.locked_overrides is None
            and req.opp_locked_overrides is None
            and req.locked_slots is None
            and req.opp_locked_slots is None
            and req.locked_scores is None
            and req.opp_locked_scores is None
        )

        def _compute_fresh_response() -> dict[str, Any]:
            snap, _, my_team, opp_team, matchup, my_locks_eff, opp_locks_eff, my_slots_eff, opp_slots_eff = _compute_matchup_object(
                cfg,
                req.week,
                req.user,
                req.locked_overrides,
                req.opp_locked_overrides,
                req.locked_slots,
                req.opp_locked_slots,
                req.locked_scores,
                req.opp_locked_scores,
                req.slot_sims,
                capture_snapshots=is_baseline,
            )
            return _build_matchup_response_dict(
                cfg=cfg,
                snap=snap,
                my_team=my_team,
                opp_team=opp_team,
                matchup=matchup,
                my_locks_eff=my_locks_eff,
                opp_locks_eff=opp_locks_eff,
                my_slots_eff=my_slots_eff,
                opp_slots_eff=opp_slots_eff,
                req=req,
            )

        if is_baseline:
            snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, req.week)
            my_team = _resolve_team(snap, req.user or cfg.username)
            opp_team = snap.find_opponent(my_team.roster_id)
            store = _get_lock_store(cfg)
            disk_fp = _matchup_lock_fp(store, snap, my_team, opp_team)
            warm_store = _get_warm_cache_store(cfg)
            m_key = (
                "matchup_resp",
                snap.league_id,
                snap.week,
                my_team.roster_id,
                opp_team.roster_id if opp_team else None,
                eff_slot_sims,
                disk_fp,
            )
            payload, cache_meta = _cached_swr(
                m_key,
                600.0,
                86400.0,
                _compute_fresh_response,
                persistent_store=None if os.getenv("PYTEST_CURRENT_TEST") else warm_store,
                persistent_id=f"matchup__{cfg.league_id}_{req.week or 'live'}_{my_team.roster_id}_{eff_slot_sims}",
                lock_fp=disk_fp,
            )
            return {**payload, "cache_meta": cache_meta}

        payload = _compute_fresh_response()
        return {
            **payload,
            "cache_meta": {
                "status": "simulated" if req.simulate else "computed",
                "cached_at_utc": _format_utc_iso(time.time()),
                "age_sec": 0.0,
                "needs_revalidate": False,
            },
        }

    @app.get("/api/league/matchups")
    def api_league_matchups(
        league_id: str | None = Query(default=None),
        week: int | None = Query(default=None),
        user: str | None = Query(default=None),
        slot_sims: int | None = Query(default=None),
    ):
        cfg = _get_cfg(league_id, user)
        eff_slot_sims = _resolve_slot_sims(slot_sims)
        snap, wk_sched, _, _, _, _ = _load_snapshot_bundles(cfg, week)
        model = _load_model_cached(cfg)
        raw_df = _load_logs_cached(cfg)
        store = _get_lock_store(cfg)
        my_team = _resolve_team(snap, user or cfg.username)
        opp_team = snap.find_opponent(my_team.roster_id)

        locks_by_roster = store.get_week_locks(snap.league_id, snap.season, snap.week)
        slots_by_roster = {
            str(t.roster_id): store.get_roster_locked_slots(snap.league_id, snap.season, snap.week, t.roster_id)
            for t in snap.teams.values()
        }
        scores_by_roster = {
            str(t.roster_id): store.get_roster_locked_scores(snap.league_id, snap.season, snap.week, t.roster_id)
            for t in snap.teams.values()
        }
        lock_fp = json.dumps({"l": locks_by_roster, "s": slots_by_roster, "sc": scores_by_roster}, sort_keys=True)

        def _build_payload():
            lw = analyze_league_week(
                snapshot=snap,
                history_df=raw_df,
                week_schedule_df=wk_sched,
                model=model,
                locks_by_roster=locks_by_roster,
                slots_by_roster=slots_by_roster,
                locked_scores_by_roster=scores_by_roster,
                n_sims=min(10_000, max(4_000, cfg.n_sims)),
                seed=cfg.seed,
                slot_sims=min(eff_slot_sims, 500),
            )
            team_res_map = lw["teams"]
            pw_probs = lw["pairwise_win_prob"]
            allplay_map = lw["allplay_win_pct"]

            teams_payload: dict[str, dict[str, Any]] = {}
            opp_name_by_rid: dict[int, str] = {}
            h2h_pct_by_rid: dict[int, float | None] = {}
            for mu in lw["matchups"]:
                ra, rb = int(mu["team_a_id"]), int(mu["team_b_id"])
                opp_name_by_rid[ra] = snap.teams[rb].display_name
                opp_name_by_rid[rb] = snap.teams[ra].display_name
                h2h_pct_by_rid[ra] = round(float(mu["win_prob_a"]) * 100.0, 1)
                h2h_pct_by_rid[rb] = round((1.0 - float(mu["win_prob_a"])) * 100.0, 1)

            for rid, t in snap.teams.items():
                res = team_res_map[rid]
                saved_map = locks_by_roster.get(str(rid), {})
                ordered_pids = list(
                    dict.fromkeys(
                        list(res["starter_ids"])
                        + [
                            pid
                            for pid in res["bench_ids"]
                            if res["plans"][pid].sleeper_score > 0
                            or bool(saved_map.get(pid) is True)
                            or len(res["plans"][pid].remaining_games) > 0
                        ]
                    )
                )
                roster_rows: list[dict[str, Any]] = []
                locked_cnt = 0
                rem_games_cnt = 0
                for pid in ordered_pids:
                    p = res["plans"][pid]
                    auto_locked = p.status in {"FINAL", "LOCKED_EARLIER"}
                    saved_locked = bool(saved_map.get(pid) is True)
                    is_locked = bool(auto_locked or saved_locked)
                    if pid in res["starter_ids"]:
                        if is_locked:
                            locked_cnt += 1
                        else:
                            rem_games_cnt += len(p.remaining_games)

                    if auto_locked:
                        lock_src = "AUTO"
                    elif saved_locked:
                        lock_src = "SAVED"
                    elif not p.can_lock_prior:
                        lock_src = "NEW ADD" if (p.lock_ineligible_reason and "New Pickup" in p.lock_ineligible_reason) else "BENCH"
                    elif p.status == "WEEK_DONE":
                        lock_src = "DONE"
                    elif p.status == "OUT":
                        lock_src = "OUT"
                    elif p.status == "PLAYED_OPEN":
                        lock_src = "OPEN"
                    else:
                        lock_src = "UPCOMING"

                    if not p.can_lock_prior and not saved_locked:
                        cur_val = None
                    else:
                        has_score = (p.sleeper_score > 0) or (p.status in {"PLAYED_OPEN", "LOCKED_USER", "LOCKED_EARLIER", "WEEK_DONE", "FINAL"})
                        cur_val = round(float(p.sleeper_score), 1) if has_score else None

                    sched_meta = _player_schedule_metrics(p, is_locked)
                    roster_rows.append(
                        {
                            "player_id": pid,
                            "slot": p.slot,
                            "lock_source": lock_src,
                            "status": p.status,
                            "player_name": p.player_name,
                            "team": p.team,
                            "injury": p.injury_status or "Healthy",
                            "current_score": cur_val,
                            "ev_total": round(float(p.ev_total), 1),
                            "ev_range": sched_meta["ev_range"],
                            "ev_cutoff": round(float(p.ev_cutoff_next), 1) if p.ev_cutoff_next is not None else None,
                            "rem_games": len(p.remaining_games),
                            "rem_schedule": sched_meta["rem_schedule"],
                            "rem_schedule_tooltip": sched_meta["rem_schedule_tooltip"],
                            "rem_games_detail": sched_meta["rem_games_detail"],
                        }
                    )

                teams_payload[str(rid)] = {
                    "roster_id": rid,
                    "display_name": t.display_name,
                    "wins": t.wins,
                    "losses": t.losses,
                    "record": f"{t.wins}-{t.losses}",
                    "matchup_id": t.matchup_id,
                    "mean": round(float(res["mean"]), 1),
                    "sd": round(float(res["sd"]), 1),
                    "p10": round(float(res["p10"]), 1),
                    "p90": round(float(res["p90"]), 1),
                    "locked_count": locked_cnt,
                    "rem_games": rem_games_cnt,
                    "draws_sample": _sample_draws(_canonical_eval_draws(res), max_points=600),
                    "roster_rows": roster_rows,
                }

            def _team_summary(rid: int) -> dict[str, Any]:
                tp = teams_payload[str(rid)]
                return {k: v for k, v in tp.items() if k not in {"roster_rows", "draws_sample"}}

            matchups_out: list[dict[str, Any]] = []
            for mu in lw["matchups"]:
                ra, rb = int(mu["team_a_id"]), int(mu["team_b_id"])
                is_mine = my_team.roster_id in (ra, rb)
                if ra == my_team.roster_id:
                    ta, tb = ra, rb
                    wp_a = float(mu["win_prob_a"])
                    wp_lo = float(mu["win_prob_low_a"])
                    wp_hi = float(mu["win_prob_high_a"])
                    m_mean = float(mu["margin_mean"])
                elif rb == my_team.roster_id:
                    ta, tb = rb, ra
                    wp_a = 1.0 - float(mu["win_prob_a"])
                    wp_lo = 1.0 - float(mu["win_prob_high_a"])
                    wp_hi = 1.0 - float(mu["win_prob_low_a"])
                    m_mean = -float(mu["margin_mean"])
                else:
                    ta, tb = ra, rb
                    wp_a = float(mu["win_prob_a"])
                    wp_lo = float(mu["win_prob_low_a"])
                    wp_hi = float(mu["win_prob_high_a"])
                    m_mean = float(mu["margin_mean"])
                snap_store = _get_snapshot_store(cfg)
                saved_snaps = snap_store.get_matchup_snapshots(snap.league_id, snap.season, snap.week, ta, tb)
                traj = compute_weekly_win_trajectory(
                    my_res=lw["teams"][ta],
                    opp_res=lw["teams"][tb],
                    history_df=raw_df,
                    week_schedule_df=wk_sched,
                    scoring=snap.scoring_settings,
                    team_a_name=snap.teams[ta].display_name,
                    team_b_name=snap.teams[tb].display_name,
                    saved_snapshots=saved_snaps,
                )
                capture_trajectory_snapshots(
                    snap_store,
                    snap.league_id,
                    snap.season,
                    snap.week,
                    ta,
                    tb,
                    traj,
                    wk_sched,
                )
                matchups_out.append(
                    {
                        "matchup_id": mu["matchup_id"],
                        "is_my_matchup": is_mine,
                        "team_a": _team_summary(ta),
                        "team_b": _team_summary(tb),
                        "win_prob_a": round(wp_a, 4),
                        "win_prob_low_a": round(wp_lo, 4),
                        "win_prob_high_a": round(wp_hi, 4),
                        "margin_mean": round(m_mean, 1),
                        "margin_sd": float(mu["margin_sd"]),
                        "win_trajectory": traj,
                    }
                )
            matchups_out.sort(key=lambda m: (0 if m["is_my_matchup"] else 1, m["matchup_id"]))

            sorted_rids = sorted(teams_payload.keys(), key=lambda r: teams_payload[r]["mean"], reverse=True)
            leaderboard_out = [
                {
                    "rank": idx + 1,
                    "roster_id": teams_payload[r]["roster_id"],
                    "display_name": teams_payload[r]["display_name"],
                    "record": teams_payload[r]["record"],
                    "opp_name": opp_name_by_rid.get(int(r), "Bye"),
                    "h2h_win_pct": h2h_pct_by_rid.get(int(r)),
                    "allplay_win_pct": allplay_map.get(int(r), 50.0),
                    "mean": teams_payload[r]["mean"],
                    "p10": teams_payload[r]["p10"],
                    "p90": teams_payload[r]["p90"],
                    "sd": teams_payload[r]["sd"],
                    "locked_count": teams_payload[r]["locked_count"],
                    "rem_games": teams_payload[r]["rem_games"],
                }
                for idx, r in enumerate(sorted_rids)
            ]

            return _sanitize(
                {
                    "league_id": snap.league_id,
                    "league_name": snap.league_name,
                    "season": snap.season,
                    "week": snap.week,
                    "my_roster_id": my_team.roster_id,
                    "opp_roster_id": opp_team.roster_id if opp_team else None,
                    "matchups": matchups_out,
                    "leaderboard": leaderboard_out,
                    "teams": teams_payload,
                    "pairwise_win_prob": pw_probs,
                }
            )

        warm_store = _get_warm_cache_store(cfg)
        payload, cache_meta = _cached_swr(
            ("league_matchups", snap.league_id, snap.week, my_team.roster_id, eff_slot_sims, lock_fp),
            600.0,
            86400.0,
            _build_payload,
            persistent_store=None if os.getenv("PYTEST_CURRENT_TEST") else warm_store,
            persistent_id=f"league_matchups__{snap.league_id}_{snap.week}_{my_team.roster_id}_{eff_slot_sims}",
            lock_fp=lock_fp,
        )
        return {**payload, "cache_meta": cache_meta}

    @app.get("/api/league/recap")
    def api_league_recap(
        league_id: str | None = Query(default=None),
        week: int | None = Query(default=None),
        user: str | None = Query(default=None),
    ):
        cfg = _get_cfg(league_id, user)
        snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, week)
        week_start, week_end = get_week_date_bounds(snap.season_start_date, snap.week)
        raw_df = _load_logs_cached(cfg)
        raw_hist = _load_manager_history_cached(cfg)
        is_live_or_future = int(snap.week) >= int(snap.live_week or snap.week)
        if is_live_or_future:
            store = _get_lock_store(cfg)
            locks_by_roster = store.get_week_locks(snap.league_id, snap.season, snap.week)
            scores_by_roster = {
                str(t.roster_id): store.get_roster_locked_scores(snap.league_id, snap.season, snap.week, t.roster_id)
                for t in snap.teams.values()
            }
        else:
            locks_by_roster = {}
            scores_by_roster = {}
        lock_fp = json.dumps({"l": locks_by_roster, "sc": scores_by_roster}, sort_keys=True)

        def _build_recap_payload():
            return _sanitize(
                build_weekly_recap(
                    snapshot=snap,
                    history_df=raw_df,
                    weekly_records=raw_hist,
                    locks_by_roster=locks_by_roster,
                    locked_scores_by_roster=scores_by_roster,
                    target_week=snap.week,
                    week_start=week_start,
                    week_end=week_end,
                )
            )

        ttl = 300.0 if is_live_or_future else 3600.0
        return _cached(
            ("recap", snap.league_id, snap.season, snap.week, lock_fp),
            ttl,
            _build_recap_payload,
        )

    @app.post("/api/guide")
    def api_guide(req: MatchupRequest):
        cfg = _get_cfg(req.league_id, req.user)
        eff_slot_sims = _resolve_slot_sims(req.slot_sims)
        snap, wk_sched, my_team, _, matchup, my_locks, opp_locks, my_slots, opp_slots = _compute_matchup_object(
            cfg,
            req.week,
            req.user,
            req.locked_overrides,
            req.opp_locked_overrides,
            req.locked_slots,
            req.opp_locked_slots,
            req.locked_scores,
            req.opp_locked_scores,
            req.slot_sims,
        )
        lock_fp = json.dumps(
            {
                "ml": my_locks,
                "ol": opp_locks,
                "ms": my_slots,
                "os": opp_slots,
                "msc": req.locked_scores,
                "osc": req.opp_locked_scores,
            },
            sort_keys=True,
        )

        def _build_guide_payload():
            ros_df, pr_df = _load_ros_and_rankings_cached(cfg, req.week)
            guide = build_weekly_team_guide(
                snapshot=snap,
                matchup=matchup,
                ros_df=ros_df,
                rankings_df=pr_df,
                week_schedule_df=wk_sched,
            )
            md = render_weekly_gameplan_md(guide)
            return _sanitize({**guide, "my_team": my_team.display_name, "markdown": md})

        return _cached(
            ("guide", snap.league_id, snap.week, my_team.roster_id, eff_slot_sims, lock_fp),
            600.0,
            _build_guide_payload,
        )

    @app.get("/api/waivers")
    def api_waivers(
        league_id: str | None = Query(default=None),
        week: int | None = Query(default=None),
        user: str | None = Query(default=None),
        slot_sims: int | None = Query(default=None),
    ):
        cfg = _get_cfg(league_id, user)
        eff_slot_sims = _resolve_slot_sims(slot_sims)
        snap, wk_sched, nxt_sched, _, _, _ = _load_snapshot_bundles(cfg, week)
        model = _load_model_cached(cfg)
        raw_df = _load_logs_cached(cfg)
        _, _, my_team, opp_team, matchup, my_locks, opp_locks, my_slots, opp_slots = _compute_matchup_object(
            cfg, week, user, None, None, slot_sims=slot_sims
        )
        store = _get_lock_store(cfg)
        my_scores = store.get_roster_locked_scores(snap.league_id, snap.season, snap.week, my_team.roster_id)
        opp_scores = (
            store.get_roster_locked_scores(snap.league_id, snap.season, snap.week, opp_team.roster_id)
            if opp_team
            else {}
        )
        lock_fp = (
            tuple(sorted((str(k), bool(v)) for k, v in my_locks.items())),
            tuple(sorted((str(k), bool(v)) for k, v in opp_locks.items())),
            tuple(sorted((str(k), str(v)) for k, v in my_slots.items())),
            tuple(sorted((str(k), str(v)) for k, v in opp_slots.items())),
            tuple(sorted((str(k), round(float(v), 2)) for k, v in my_scores.items())),
            tuple(sorted((str(k), round(float(v), 2)) for k, v in opp_scores.items())),
        )
        cache_key = ("waivers", snap.league_id, snap.week, my_team.roster_id, eff_slot_sims, lock_fp)

        def _compute_waivers():
            opp_draws = matchup["opp"]["total_draws"] if matchup["opp"] else None
            ros_df = _load_ros_cached(cfg, week)
            w_df = rank_waiver_targets(
                snapshot=snap,
                history_df=raw_df,
                week_schedule_df=wk_sched,
                next_week_schedule_df=nxt_sched,
                model=model,
                my_analysis=matchup["my"],
                opp_draws=opp_draws,
                n_sims=cfg.n_sims,
                seed=cfg.seed,
                ros_df=ros_df,
            )
            if len(w_df) > 0:
                w_df = w_df.copy()
                w_df["win_pct_gain_pct"] = (w_df["win_pct_gain"] * 100.0).round(2)
            rows = _sanitize(w_df)
            non_ir = [r for r in rows if not r.get("is_ir_stash")]
            top3_short = sorted(
                non_ir,
                key=lambda r: (
                    float(r.get("win_pct_gain_pct") if r.get("win_pct_gain_pct") is not None else -999.0),
                    float(r.get("ev_gain") or 0.0),
                    float(r.get("rem_week_ev") or 0.0),
                    float(r.get("next_week_ev") or 0.0),
                ),
                reverse=True,
            )[:3]
            top3_ros = sorted(
                rows,
                key=lambda r: float(r.get("ros_weekly_ev") or 0.0) + 0.08 * float(r.get("breakout_score") or 50.0),
                reverse=True,
            )[:3]
            return _sanitize(
                {
                    "week": snap.week,
                    "rows": rows,
                    "top3": top3_short,
                    "top3_short": top3_short,
                    "top3_ros": top3_ros,
                }
            )

        return _cached(cache_key, 300.0, _compute_waivers)

    @app.get("/api/ros")
    def api_ros(
        league_id: str | None = Query(default=None),
        week: int | None = Query(default=None),
        user: str | None = Query(default=None),
    ):
        cfg = _get_cfg(league_id, user)
        snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, week)
        ros_df, _ = _load_ros_and_rankings_cached(cfg, week)
        val_map = ros_df.set_index("player_id").to_dict(orient="index") if len(ros_df) > 0 else {}
        if len(ros_df) > 0 and "rostered" in ros_df.columns:
            fa_df = ros_df[~ros_df["rostered"]]
        else:
            fa_df = ros_df
        rep_wk = float(fa_df["weekly_lockin_ev"].head(15).mean()) if len(fa_df) > 0 else 20.0
        rep_po = float(fa_df["playoff_weekly_ev"].head(15).mean()) if len(fa_df) > 0 else rep_wk
        rep_hlth = float(fa_df["healthy_weekly_ev"].head(15).mean()) if len(fa_df) > 0 and "healthy_weekly_ev" in fa_df.columns else rep_wk
        rep_po_hlth = float(fa_df["playoff_healthy_ev"].head(15).mean()) if len(fa_df) > 0 and "playoff_healthy_ev" in fa_df.columns else rep_po
        team_rosters: dict[str, list[dict[str, Any]]] = {}
        for t in snap.teams.values():
            plist: list[dict[str, Any]] = []
            for pid in t.players:
                info = snap.players_db.get(pid)
                if not info:
                    continue
                v = val_map.get(pid, {})
                hlth_pct = int(
                    round(
                        float(
                            v.get(
                                "ros_health_pct",
                                default_ros_health_prob(
                                    info.injury_status,
                                    age=info.age,
                                    height_in=info.height_in,
                                    injury_body_part=info.injury_body_part,
                                )
                                * 100.0,
                            )
                        )
                    )
                )
                plist.append(
                    {
                        "player_id": pid,
                        "full_name": info.full_name,
                        "team": info.team,
                        "positions": "/".join(info.fantasy_positions),
                        "fantasy_positions": list(info.fantasy_positions),
                        "injury_status": info.injury_status or "Healthy",
                        "default_health_pct": hlth_pct,
                        "weekly_lockin_ev": round(float(v.get("weekly_lockin_ev", 15.0)), 2),
                        "healthy_weekly_ev": round(float(v.get("healthy_weekly_ev", 15.0)), 2),
                        "playoff_weekly_ev": round(float(v.get("playoff_weekly_ev", 15.0)), 2),
                        "playoff_healthy_ev": round(float(v.get("playoff_healthy_ev", 15.0)), 2),
                        "ros_health_pct": hlth_pct,
                    }
                )
            team_rosters[t.display_name] = plist
        starting_slots = [s for s in snap.roster_positions if s not in {"BN", "IR"}]
        return _sanitize(
            {
                "rows": ros_df.head(120),
                "team_rosters": team_rosters,
                "roster_positions": starting_slots,
                "replacement_ev": {
                    "weekly": round(rep_wk, 2),
                    "playoff": round(rep_po, 2),
                    "healthy_weekly": round(rep_hlth, 2),
                    "healthy_playoff": round(rep_po_hlth, 2),
                },
            }
        )

    @app.post("/api/trade/evaluate")
    def api_trade_evaluate(req: TradeEvaluateRequest):
        cfg = _get_cfg(req.league_id, req.user)
        snap, _, _, fut_sched, po_start, po_end = _load_snapshot_bundles(cfg, req.week)
        my_team = _resolve_team(snap, req.user or cfg.username)
        try:
            partner_team = snap.find_team_by_username(req.partner)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if req.health_overrides:
            model = _load_model_cached(cfg)
            raw_df = _load_logs_cached(cfg)
            ros_eval_df = compute_ros_valuations(
                history_df=raw_df,
                future_schedule_df=fut_sched,
                playoff_start_date=po_start,
                playoff_end_date=po_end,
                snapshot=snap,
                model=model,
                health_overrides=req.health_overrides,
                seed=cfg.seed,
            )
        else:
            ros_eval_df, _ = _load_ros_and_rankings_cached(cfg, req.week)
        res = evaluate_trade(
            team_a=my_team,
            team_b=partner_team,
            give_a_ids=req.give_a_ids,
            give_b_ids=req.give_b_ids,
            ros_df=ros_eval_df,
            snapshot=snap,
            use_healthy_only=req.use_healthy_only,
        )
        return _sanitize({**res, "team_a": my_team.display_name, "team_b": partner_team.display_name})

    @app.get("/api/rankings")
    def api_rankings(
        league_id: str | None = Query(default=None),
        week: int | None = Query(default=None),
        healthy_only: bool = Query(default=False),
    ):
        cfg = _get_cfg(league_id)
        snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, week)
        ros_df, pr_df_default = _load_ros_and_rankings_cached(cfg, week)
        if healthy_only:
            def _compute_healthy():
                client = SleeperClient(cache_dir=cfg.cache_dir)
                return simulate_league_season(
                    snap,
                    ros_df,
                    client=client,
                    n_sims=cfg.season_sims,
                    seed=cfg.seed,
                    use_healthy_only=True,
                )

            pr_df = _cached(("rankings", cfg.league_id, snap.week, True), 1800.0, _compute_healthy)
        else:
            pr_df = pr_df_default
        return _sanitize({"healthy_only": healthy_only, "rows": pr_df})

    @app.get("/api/history")
    def api_history(
        league_id: str | None = Query(default=None),
        season: str = Query(default="current"),
        include_playoffs: bool = Query(default=False),
    ):
        cfg = _get_cfg(league_id)
        snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, None)
        raw_hist = _load_manager_history_cached(cfg)
        if not raw_hist:
            return _sanitize(
                {
                    "meta": {"n_weeks": 0},
                    "seasons_available": [],
                    "summary": [],
                    "weekly": [],
                    "matrix": {"managers": [], "values": []},
                    "opt_matrix": {"managers": [], "values": []},
                }
            )
        raw_df = _load_logs_cached(cfg)
        mh = analyze_manager_history(
            raw_hist,
            season_filter=season,
            include_playoffs=include_playoffs,
            history_df=raw_df,
            players_db=snap.players_db,
            scoring=snap.scoring_settings,
            roster_positions=snap.roster_positions,
        )
        mat_df = mh["matrix_df"]
        matrix_payload = {
            "managers": [str(c) for c in mat_df.columns] if len(mat_df) > 0 else [],
            "values": _sanitize(mat_df.to_numpy().tolist()) if len(mat_df) > 0 else [],
        }
        opt_mat_df = mh["opt_matrix_df"]
        opt_matrix_payload = {
            "managers": [str(c) for c in opt_mat_df.columns] if len(opt_mat_df) > 0 else [],
            "values": _sanitize(opt_mat_df.to_numpy().tolist()) if len(opt_mat_df) > 0 else [],
        }
        return _sanitize(
            {
                "meta": mh["meta"],
                "seasons_available": mh["seasons_available"],
                "summary": mh["summary_df"],
                "weekly": mh["weekly_df"],
                "matrix": matrix_payload,
                "opt_matrix": opt_matrix_payload,
            }
        )

    @app.get("/api/draft")
    def api_draft(league_id: str | None = Query(default=None)):
        cfg = _get_cfg(league_id)
        snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, None)

        def _build_draft_payload():
            raw_df = _load_logs_cached(cfg)
            draft_picks, adp_map = _load_draft_and_adp_cached(cfg, snap.season, snap.scoring_settings)
            if not draft_picks:
                return _sanitize(
                    {
                        "summary": {"total_picks": 0},
                        "team_grades": [],
                        "picks": [],
                        "undrafted": [],
                        "round_summary": [],
                    }
                )
            da = analyze_draft(
                snapshot=snap,
                history_df=raw_df,
                draft_picks=draft_picks,
                adp_map=adp_map,
                scoring=snap.scoring_settings,
            )
            return _sanitize(
                {
                    "summary": da["summary"],
                    "team_grades": da["team_grades_df"],
                    "picks": da["picks_df"],
                    "undrafted": da["undrafted_df"].head(30),
                    "round_summary": da["round_summary_df"],
                }
            )

        return _cached(("draft", snap.league_id, snap.season), 900.0, _build_draft_payload)

    @app.get("/api/backtest")
    def api_backtest_get():
        cfg = load_config()
        sim_cfg = _sim_config_payload(cfg)
        if not cfg.backtest_report_path.exists():
            return _sanitize({"ready": False, "sim_config": sim_cfg})
        rep = json.loads(cfg.backtest_report_path.read_text(encoding="utf-8"))
        if not rep.get("minutes_feature_importance") and sim_cfg.get("minutes_feature_importance"):
            rep["minutes_feature_importance"] = sim_cfg["minutes_feature_importance"]
        return _sanitize({"ready": True, "sim_config": sim_cfg, **rep})

    @app.post("/api/backtest/run")
    def api_backtest_run(
        league_id: str | None = Query(default=None, max_length=64, pattern=_LEAGUE_ID_PATTERN),
    ):
        _require_auth_user(require_admin=True)
        cfg = _get_cfg(league_id)
        snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, None)
        raw_df = _load_logs_cached(cfg)
        rep = run_walk_forward_backtest(
            raw_df,
            scoring=snap.scoring_settings,
            report_path=cfg.backtest_report_path,
            seed=cfg.seed,
            player_bio_map=load_player_bio_map(cfg.cache_dir),
        )
        return _sanitize({"ready": True, "sim_config": _sim_config_payload(cfg), **rep})

    @app.post("/api/refresh")
    def api_refresh(
        league_id: str | None = Query(default=None, max_length=64, pattern=_LEAGUE_ID_PATTERN),
    ):
        _require_auth_user(require_admin=True)
        cfg = _get_cfg(league_id)
        counts = run_fetch_data(cfg, include_prev_season=not cfg.game_logs_25_26_path.exists())
        if cfg.cache_dir.exists():
            for p in cfg.cache_dir.glob("sched_wk_*.parquet"):
                p.unlink(missing_ok=True)
            for p in cfg.cache_dir.glob("sleeper_stats_wk_*.json"):
                p.unlink(missing_ok=True)
            (cfg.cache_dir / "players_nba.json").unlink(missing_ok=True)
            (cfg.cache_dir / "sleeper_players.json").unlink(missing_ok=True)
        clear_caches()
        return _sanitize({"status": "ok", "counts": counts})

    @app.post("/api/cache/revalidate")
    def api_cache_revalidate(req: RevalidateRequest):
        cfg = _get_cfg(req.league_id, req.user)
        eff_slot_sims = _resolve_slot_sims(req.slot_sims)
        cd_key = (
            str(cfg.league_id),
            req.week if (req.week and req.week > 0) else None,
            str(req.user or cfg.username or "").strip().lower(),
            eff_slot_sims,
            bool(req.sync_boxscores),
        )
        now_mono = time.monotonic()
        with _REVALIDATE_COOLDOWN_LOCK:
            last_ts = _REVALIDATE_COOLDOWN.get(cd_key, -1e9)
            if (now_mono - last_ts) < 45.0:
                return _sanitize(
                    {
                        "status": "cooldown",
                        "refreshed": False,
                        "synced_boxscores": False,
                    }
                )
            _REVALIDATE_COOLDOWN[cd_key] = now_mono

        lock_ctx = _CLOUD_COMPUTE_LOCK if os.getenv("K_SERVICE") else None
        if lock_ctx is not None:
            lock_ctx.acquire()
        try:
            synced = _maybe_sync_recent_boxscores(cfg, force=bool(req.sync_boxscores))
            _invalidate_prefix("snapshot_bundle")
            _invalidate_prefix("matchup_obj")
            _invalidate_prefix("matchup_resp")
            _invalidate_prefix("league_matchups")
            _invalidate_prefix("bootstrap_resp")

            snap, _, my_team, opp_team, matchup, my_locks_eff, opp_locks_eff, my_slots_eff, opp_slots_eff = _compute_matchup_object(
                cfg,
                req.week,
                req.user,
                slot_sims=eff_slot_sims,
                capture_snapshots=True,
            )
            now_ep = time.time()
            now_iso = _format_utc_iso(now_ep)
            today_et = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")

            # Warm baseline matchup response cache directly via handler helper
            warm_store = _get_warm_cache_store(cfg)
            base_resp = _build_matchup_response_dict(
                cfg=cfg,
                snap=snap,
                my_team=my_team,
                opp_team=opp_team,
                matchup=matchup,
                my_locks_eff=my_locks_eff,
                opp_locks_eff=opp_locks_eff,
                my_slots_eff=my_slots_eff,
                opp_slots_eff=opp_slots_eff,
                req=MatchupRequest(
                    league_id=cfg.league_id,
                    week=req.week,
                    user=req.user,
                    slot_sims=eff_slot_sims,
                ),
            )
            store = _get_lock_store(cfg)
            disk_fp = _matchup_lock_fp(store, snap, my_team, opp_team)
            m_key = ("matchup_resp", snap.league_id, snap.week, my_team.roster_id, opp_team.roster_id if opp_team else None, eff_slot_sims, disk_fp)
            with _CACHE_LOCK:
                _CACHE_STORE[m_key] = (time.monotonic(), base_resp)
                _CACHE_TIMESTAMPS[m_key] = (now_ep, today_et)
            warm_store.set(
                f"matchup__{cfg.league_id}_{req.week or 'live'}_{my_team.roster_id}_{eff_slot_sims}",
                base_resp,
                lock_fp=disk_fp,
                nba_date_et=today_et,
            )

            # When sync_boxscores=True (e.g. post-slate morning cron), also warm league matchups & capture ALL pairs
            if req.sync_boxscores:
                try:
                    api_league_matchups(
                        league_id=cfg.league_id,
                        week=req.week,
                        user=req.user,
                        slot_sims=eff_slot_sims,
                    )
                except Exception:
                    pass

            return _sanitize(
                {
                    "status": "ok",
                    "refreshed": True,
                    "synced_boxscores": bool(synced),
                    "cached_at_utc": now_iso,
                    "week": snap.week,
                    "snapshot_days": (matchup.get("win_trajectory") or {}).get("snapshot_days", 0),
                }
            )
        finally:
            if lock_ctx is not None:
                lock_ctx.release()

    app.state.handlers = {
        "bootstrap": bootstrap,
        "matchup": api_matchup,
        "league_matchups": api_league_matchups,
        "guide": api_guide,
        "waivers": api_waivers,
        "ros": api_ros,
        "rankings": api_rankings,
        "history": api_history,
        "draft": api_draft,
        "backtest": api_backtest_get,
        "cache_revalidate": api_cache_revalidate,
    }
    return app


app = create_app()
