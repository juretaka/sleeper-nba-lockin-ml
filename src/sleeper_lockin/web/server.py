"""FastAPI server exposing live Sleeper Lock-In analytics & Pro HTML/JS dashboard."""

from __future__ import annotations

import html
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sleeper_lockin.cli import get_week_date_bounds, load_combined_game_logs, run_fetch_data
from sleeper_lockin.config import SuiteConfig, load_config
from sleeper_lockin.data.espn import fetch_schedule_range
from sleeper_lockin.data.sleeper import SleeperClient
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
from sleeper_lockin.lock_store import LockStateStore
from sleeper_lockin.model import LockInHybridModel

STATIC_DIR = Path(__file__).resolve().parent / "static"

_CACHE_LOCK = threading.Lock()
_CACHE_STORE: dict[tuple[Any, ...], tuple[float, Any]] = {}
_LOCK_STORE_GUARD = threading.Lock()
_LOCK_STORES: dict[Path, LockStateStore] = {}


def _get_lock_store(cfg: SuiteConfig) -> LockStateStore:
    p = cfg.lock_states_path.resolve()
    with _LOCK_STORE_GUARD:
        store = _LOCK_STORES.get(p)
        if store is None:
            store = LockStateStore(p)
            _LOCK_STORES[p] = store
        return store


def clear_caches() -> None:
    """Clear all server-side TTL caches (preserving loaded model singleton)."""
    with _CACHE_LOCK:
        for k in list(_CACHE_STORE.keys()):
            if k[0] != "model":
                _CACHE_STORE.pop(k, None)


def _invalidate_prefix(prefix: str) -> None:
    with _CACHE_LOCK:
        for k in list(_CACHE_STORE.keys()):
            if k[0] == prefix:
                _CACHE_STORE.pop(k, None)


def _cached(key: tuple[Any, ...], ttl_sec: float, fn) -> Any:
    """Thread-safe TTL cache helper."""
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _CACHE_STORE.get(key)
        if hit is not None and (now - hit[0]) < ttl_sec:
            return hit[1]
    val = fn()
    with _CACHE_LOCK:
        _CACHE_STORE[key] = (time.monotonic(), val)
    return val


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
        cut_txt = f", cut {float(cut):.1f}" if cut is not None else ""
        compact_parts.append(f"{lbl}: {mu:.1f} ({q16:.0f}–{q84:.0f}{cut_txt})")
        tip_parts.append(
            f"{lbl} → EV {mu:.1f} | 68% {q16:.0f}–{q84:.0f} | "
            + (f"Lock Cut {float(cut):.1f} | " if cut is not None else "Final Game | ")
            + f"{mins:.0f}m · O/U {ou:.0f}"
        )
        detail_list.append(
            {
                "label": lbl,
                "mu": round(mu, 1),
                "q16": round(q16, 1),
                "q84": round(q84, 1),
                "ev_cutoff": round(float(cut), 1) if cut is not None else None,
                "pred_minutes": round(mins, 1),
                "vegas_total": round(ou, 1),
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


def _load_ros_and_rankings_cached(cfg: SuiteConfig, week: int | None):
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

    ros_df = _cached(("ros", cfg.league_id, snap.week, str(cfg.model_path)), 1800.0, _compute_ros)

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


class MatchupRequest(BaseModel):
    league_id: str | None = None
    week: int | None = None
    user: str | None = None
    locked_overrides: dict[str, bool] | None = None
    opp_locked_overrides: dict[str, bool] | None = None
    locked_slots: dict[str, str] | None = None
    opp_locked_slots: dict[str, str] | None = None
    locked_scores: dict[str, float] | None = None
    opp_locked_scores: dict[str, float] | None = None
    slot_sims: int | None = None


class LockUpdateRequest(BaseModel):
    league_id: str | None = None
    week: int | None = None
    roster_id: int
    player_id: str
    locked: bool | None = None
    slot: str | None = None
    score: float | None = None
    game_label: str | None = None


class LockBatchItem(BaseModel):
    player_id: str
    locked: bool | None = True
    slot: str | None = None
    score: float | None = None
    game_label: str | None = None


class LockBatchRequest(BaseModel):
    league_id: str | None = None
    week: int | None = None
    roster_id: int
    locks: list[LockBatchItem] = Field(default_factory=list)


class TradeEvaluateRequest(BaseModel):
    league_id: str | None = None
    week: int | None = None
    user: str | None = None
    partner: str
    give_a_ids: list[str] = Field(default_factory=list)
    give_b_ids: list[str] = Field(default_factory=list)
    use_healthy_only: bool = False
    health_overrides: dict[str, float] = Field(default_factory=dict)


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
        "model_version": str(meta.get("version", "v6.1")),
        "n_features": int(meta.get("n_features", len(V6_FEATURES))),
        "n_training_rows": meta.get("n_training_rows"),
        "date_min": meta.get("date_min"),
        "date_max": meta.get("date_max"),
        "tier_scales": meta.get("tier_scales") or {},
        "minutes_feature_importance": meta.get("minutes_feature_importance") or [],
    }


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
):
    eff_slot_sims = _resolve_slot_sims(slot_sims)
    snap, wk_sched, _, _, _, _ = _load_snapshot_bundles(cfg, week)
    model = _load_model_cached(cfg)
    raw_df = _load_logs_cached(cfg)
    my_team = snap.find_team_by_username(user or cfg.username)
    opp_team = snap.find_opponent(my_team.roster_id)
    store = _get_lock_store(cfg)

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
        ),
    )
    return snap, wk_sched, my_team, opp_team, matchup, my_locks, opp_locks, my_slots, opp_slots


def create_app() -> FastAPI:
    from starlette.middleware.gzip import GZipMiddleware

    app = FastAPI(title="Sleeper NBA Lock-In Pro Suite", version="0.6.0")
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    @app.get("/static/plotly.min.js")
    def serve_plotly_js():
        try:
            import plotly
            p = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
            if p.exists():
                return FileResponse(p, media_type="application/javascript")
        except Exception:
            pass
        raise HTTPException(status_code=404, detail="plotly.min.js not found")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        idx = STATIC_DIR / "index.html"
        if not idx.exists():
            raise HTTPException(status_code=404, detail="Frontend assets missing.")
        return FileResponse(idx)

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

    @app.get("/api/bootstrap")
    def bootstrap(
        league_id: str | None = Query(default=None),
        week: int | None = Query(default=None),
        user: str | None = Query(default=None),
    ):
        cfg = _get_cfg(league_id, user)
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
        try:
            my_team = snap.find_team_by_username(user or cfg.username)
        except Exception:
            my_team = teams_sorted[0]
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

    @app.get("/api/locks")
    def api_locks_get(
        league_id: str | None = Query(default=None),
        week: int | None = Query(default=None),
    ):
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
        cfg = _get_cfg(req.league_id)
        snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, req.week)
        store = _get_lock_store(cfg)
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
        lock_entries_by_roster = store.get_week_lock_entries(snap.league_id, snap.season, snap.week)
        _invalidate_prefix("league_matchups")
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
        locks_by_roster = store.set_roster_locks_batch(
            snap.league_id,
            snap.season,
            snap.week,
            req.roster_id,
            items,
        )
        lock_entries_by_roster = store.get_week_lock_entries(snap.league_id, snap.season, snap.week)
        _invalidate_prefix("league_matchups")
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
        league_id: str | None = Query(default=None),
        week: int | None = Query(default=None),
        roster_id: int | None = Query(default=None),
    ):
        cfg = _get_cfg(league_id)
        snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, week)
        store = _get_lock_store(cfg)
        locks_by_roster = store.clear_roster_locks(
            snap.league_id,
            snap.season,
            snap.week,
            roster_id=roster_id,
        )
        lock_entries_by_roster = store.get_week_lock_entries(snap.league_id, snap.season, snap.week)
        _invalidate_prefix("league_matchups")
        return _sanitize(
            {
                "league_id": snap.league_id,
                "season": snap.season,
                "week": snap.week,
                "locks_by_roster": locks_by_roster,
                "lock_entries_by_roster": lock_entries_by_roster,
            }
        )

    @app.post("/api/matchup")
    def api_matchup(req: MatchupRequest):
        cfg = _get_cfg(req.league_id, req.user)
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
        )
        store = _get_lock_store(cfg)
        my_scores_eff = (
            {str(k): float(v) for k, v in req.locked_scores.items() if v is not None}
            if req.locked_scores is not None
            else store.get_roster_locked_scores(snap.league_id, snap.season, snap.week, my_team.roster_id)
        )
        opp_scores_eff = (
            {str(k): float(v) for k, v in req.opp_locked_scores.items() if v is not None}
            if req.opp_locked_scores is not None
            else (
                store.get_roster_locked_scores(snap.league_id, snap.season, snap.week, opp_team.roster_id)
                if opp_team
                else {}
            )
        )
        my_labels_eff = store.get_roster_locked_game_labels(snap.league_id, snap.season, snap.week, my_team.roster_id)
        opp_labels_eff = (
            store.get_roster_locked_game_labels(snap.league_id, snap.season, snap.week, opp_team.roster_id)
            if opp_team
            else {}
        )
        my_res = matchup["my"]
        opp_res = matchup["opp"]
        wp = matchup["win_prob"]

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
        ) -> list[dict]:
            if not res_obj:
                return []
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
            rows_out: list[dict] = []
            for pid in ordered_pids:
                p = res_obj["plans"][pid]
                d = decisions_by_pid.get(pid) if is_mine else None
                final_locked = p.status == "FINAL"
                detected_earlier = p.status == "LOCKED_EARLIER"
                auto_locked = final_locked
                saved_locked = bool(saved_map.get(pid) is True)
                is_locked = bool(final_locked or detected_earlier or saved_locked)
                if final_locked or detected_earlier:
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
                        "rem_schedule": sched_meta["rem_schedule"],
                        "rem_schedule_tooltip": sched_meta["rem_schedule_tooltip"],
                        "rem_games_detail": sched_meta["rem_games_detail"],
                        "next_min": round(float(d["next_min"]), 1) if d else (round(float(next_g0["pred_minutes"]), 1) if next_g0 else None),
                        "vegas_total": round(float(d["vegas_total"]), 1) if d else (round(float(next_g0["vegas_total"]), 1) if next_g0 else None),
                        "rem_games": len(p.remaining_games),
                    }
                )
            return rows_out

        my_lock_rows = _build_lock_rows(
            my_res, my_team, my_locks_eff, my_slots_eff, my_scores_eff, my_labels_eff, is_mine=True
        )
        opp_lock_rows = _build_lock_rows(
            opp_res, opp_team, opp_locks_eff, opp_slots_eff, opp_scores_eff, opp_labels_eff, is_mine=False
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

        wp_low = matchup.get("win_prob_low")
        wp_high = matchup.get("win_prob_high")
        margin_sd = matchup.get("margin_sd")
        if opp_res and opp_team and wp is not None and (wp_low is None or wp_high is None or margin_sd is None):
            odds_fb = _compute_matchup_odds(_canonical_eval_draws(my_res), _canonical_eval_draws(opp_res))
            wp_low = odds_fb["win_prob_low"]
            wp_high = odds_fb["win_prob_high"]
            margin_sd = round(float(odds_fb["margin_sd"]), 1)

        return _sanitize(
            {
                "league_id": snap.league_id,
                "season": snap.season,
                "week": snap.week,
                "my_roster_id": my_team.roster_id,
                "opp_roster_id": opp_team.roster_id if opp_team else None,
                "my_saved_locks": my_locks_eff,
                "opp_saved_locks": opp_locks_eff,
                "my_saved_slots": my_slots_eff,
                "opp_saved_slots": opp_slots_eff,
                "win_prob": wp,
                "win_prob_low": wp_low,
                "win_prob_high": wp_high,
                "margin_mean": matchup["margin_mean"],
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
                "lineup": lineup_out,
                "sim_config": _sim_config_payload(cfg, req.slot_sims),
            }
        )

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
        try:
            my_team = snap.find_team_by_username(user or cfg.username)
        except Exception:
            my_team = next(iter(snap.teams.values()))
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

        def _compute_all():
            return analyze_league_week(
                snapshot=snap,
                history_df=raw_df,
                week_schedule_df=wk_sched,
                model=model,
                locks_by_roster=locks_by_roster,
                slots_by_roster=slots_by_roster,
                locked_scores_by_roster=scores_by_roster,
                n_sims=min(10_000, max(4_000, cfg.n_sims)),
                seed=cfg.seed,
                slot_sims=eff_slot_sims,
            )

        lw = _cached(("league_matchups", snap.league_id, snap.week, eff_slot_sims, lock_fp), 600.0, _compute_all)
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
            traj = compute_weekly_win_trajectory(
                my_res=lw["teams"][ta],
                opp_res=lw["teams"][tb],
                history_df=raw_df,
                week_schedule_df=wk_sched,
                scoring=snap.scoring_settings,
                team_a_name=snap.teams[ta].display_name,
                team_b_name=snap.teams[tb].display_name,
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

    @app.post("/api/guide")
    def api_guide(req: MatchupRequest):
        cfg = _get_cfg(req.league_id, req.user)
        snap, wk_sched, my_team, _, matchup, _, _, _, _ = _compute_matchup_object(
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

    @app.get("/api/waivers")
    def api_waivers(
        league_id: str | None = Query(default=None),
        week: int | None = Query(default=None),
        user: str | None = Query(default=None),
        slot_sims: int | None = Query(default=None),
    ):
        cfg = _get_cfg(league_id, user)
        snap, wk_sched, nxt_sched, _, _, _ = _load_snapshot_bundles(cfg, week)
        model = _load_model_cached(cfg)
        raw_df = _load_logs_cached(cfg)
        _, _, _, _, matchup, _, _, _, _ = _compute_matchup_object(cfg, week, user, None, None, slot_sims=slot_sims)
        opp_draws = matchup["opp"]["total_draws"] if matchup["opp"] else None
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
        )
        if len(w_df) > 0:
            w_df = w_df.copy()
            w_df["win_pct_gain_pct"] = (w_df["win_pct_gain"] * 100.0).round(2)
        rows = _sanitize(w_df)
        return _sanitize({"week": snap.week, "rows": rows, "top3": rows[:3]})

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
                plist.append(
                    {
                        "player_id": pid,
                        "full_name": info.full_name,
                        "team": info.team,
                        "positions": "/".join(info.fantasy_positions),
                        "fantasy_positions": list(info.fantasy_positions),
                        "injury_status": info.injury_status or "Healthy",
                        "default_health_pct": int(round(default_ros_health_prob(info.injury_status) * 100)),
                        "weekly_lockin_ev": round(float(v.get("weekly_lockin_ev", 15.0)), 2),
                        "healthy_weekly_ev": round(float(v.get("healthy_weekly_ev", 15.0)), 2),
                        "playoff_weekly_ev": round(float(v.get("playoff_weekly_ev", 15.0)), 2),
                        "playoff_healthy_ev": round(float(v.get("playoff_healthy_ev", 15.0)), 2),
                        "ros_health_pct": int(round(float(v.get("ros_health_pct", default_ros_health_prob(info.injury_status) * 100.0)))),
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
        my_team = snap.find_team_by_username(req.user or cfg.username)
        partner_team = snap.find_team_by_username(req.partner)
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
    def api_backtest_run(league_id: str | None = Query(default=None)):
        cfg = _get_cfg(league_id)
        snap, _, _, _, _, _ = _load_snapshot_bundles(cfg, None)
        raw_df = _load_logs_cached(cfg)
        rep = run_walk_forward_backtest(
            raw_df,
            scoring=snap.scoring_settings,
            report_path=cfg.backtest_report_path,
            seed=cfg.seed,
        )
        return _sanitize({"ready": True, "sim_config": _sim_config_payload(cfg), **rep})

    @app.post("/api/refresh")
    def api_refresh(league_id: str | None = Query(default=None)):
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
    }
    return app


app = create_app()
