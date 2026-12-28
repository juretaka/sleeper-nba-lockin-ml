"""Static GitHub Pages exporter for the full 9-tab Sleeper Lock-In Pro Dashboard."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sleeper_lockin.config import SuiteConfig
from sleeper_lockin.web.server import STATIC_DIR, MatchupRequest, create_app

DEFAULT_ACTIONS_URL = "https://github.com/juretaka/sleeper-nba-lockin-ml/actions/workflows/daily_update.yml"
STATIC_ASSETS = ("styles.css", "tables.js", "charts.js", "auth.js", "app.js")


def _write_json(path: Path, payload: Any) -> int:
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False, default=str)
    path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def export_static_dashboard(
    cfg: SuiteConfig,
    week: int | None = None,
    docs_dir: Path | None = None,
    actions_url: str = DEFAULT_ACTIONS_URL,
) -> dict[str, Any]:
    """Export static assets and precomputed JSON snapshots for all 9 tabs into ``docs/``.

    Parameters
    ----------
    cfg:
        Suite configuration identifying the target Sleeper league, user, and paths.
    week:
        Optional fantasy week override; ``None`` uses the live Sleeper week.
    docs_dir:
        Destination directory (defaults to ``cfg.docs_dir``).
    actions_url:
        GitHub Actions workflow URL linked from the static-mode refresh banner.
    """
    out_dir = Path(docs_dir) if docs_dir is not None else cfg.docs_dir
    out_static = out_dir / "static"
    out_data = out_dir / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_static.mkdir(parents=True, exist_ok=True)
    out_data.mkdir(parents=True, exist_ok=True)

    # Disable Jekyll processing on GitHub Pages
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    # Copy SPA assets verbatim
    for fname in STATIC_ASSETS:
        src = STATIC_DIR / fname
        if src.exists():
            shutil.copy2(src, out_static / fname)
    assets_src = STATIC_DIR / "assets"
    if assets_src.exists():
        shutil.copytree(assets_src, out_static / "assets", dirs_exist_ok=True)

    # Generate docs/index.html with relative paths and static-mode flag injected
    idx_src = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    idx_html = idx_src.replace('"/static/', '"./static/')
    flag_script = "  <script>window.LOCKIN_STATIC_MODE = true;</script>\n"
    anchor = '  <script src="./static/tables.js'
    if anchor in idx_html:
        idx_html = idx_html.replace(anchor, flag_script + anchor, 1)
    else:
        idx_html = idx_html.replace("</body>", flag_script + "</body>", 1)
    (out_dir / "index.html").write_text(idx_html, encoding="utf-8")

    app = create_app()
    h = app.state.handlers
    mu_req = MatchupRequest(league_id=cfg.league_id, week=week, user=cfg.username)

    files_written: dict[str, int] = {}
    boot = h["bootstrap"](league_id=cfg.league_id, week=week, user=cfg.username)
    files_written["bootstrap.json"] = _write_json(out_data / "bootstrap.json", boot)

    active_user = str(boot.get("selected_user") or cfg.username)
    mu_req = MatchupRequest(league_id=cfg.league_id, week=week, user=active_user)

    files_written["matchup.json"] = _write_json(out_data / "matchup.json", h["matchup"](mu_req))
    files_written["league_matchups.json"] = _write_json(
        out_data / "league_matchups.json",
        h["league_matchups"](league_id=cfg.league_id, week=week, user=active_user),
    )
    files_written["guide.json"] = _write_json(out_data / "guide.json", h["guide"](mu_req))
    files_written["waivers.json"] = _write_json(
        out_data / "waivers.json",
        h["waivers"](league_id=cfg.league_id, week=week, user=active_user),
    )
    files_written["ros.json"] = _write_json(
        out_data / "ros.json",
        h["ros"](league_id=cfg.league_id, week=week, user=active_user),
    )
    files_written["rankings_adj.json"] = _write_json(
        out_data / "rankings_adj.json",
        h["rankings"](league_id=cfg.league_id, week=week, healthy_only=False),
    )
    files_written["rankings_healthy.json"] = _write_json(
        out_data / "rankings_healthy.json",
        h["rankings"](league_id=cfg.league_id, week=week, healthy_only=True),
    )

    # Manager history across current, all, and past seasons (regular & playoffs)
    hist_cur_reg = h["history"](league_id=cfg.league_id, season="current", include_playoffs=False)
    files_written["history_current_reg.json"] = _write_json(out_data / "history_current_reg.json", hist_cur_reg)
    files_written["history_current_po.json"] = _write_json(
        out_data / "history_current_po.json",
        h["history"](league_id=cfg.league_id, season="current", include_playoffs=True),
    )
    files_written["history_all_reg.json"] = _write_json(
        out_data / "history_all_reg.json",
        h["history"](league_id=cfg.league_id, season="all", include_playoffs=False),
    )
    files_written["history_all_po.json"] = _write_json(
        out_data / "history_all_po.json",
        h["history"](league_id=cfg.league_id, season="all", include_playoffs=True),
    )

    history_keys = ["current_reg", "current_po", "all_reg", "all_po"]
    seasons_avail = [str(s) for s in (hist_cur_reg.get("seasons_available") or [])]
    for s in seasons_avail[1:]:
        safe_s = "".join(ch for ch in s if ch.isalnum() or ch in {"-", "_"})
        if not safe_s:
            continue
        for po_flag, suffix in ((False, "reg"), (True, "po")):
            k = f"{safe_s}_{suffix}"
            fname = f"history_{k}.json"
            files_written[fname] = _write_json(
                out_data / fname,
                h["history"](league_id=cfg.league_id, season=s, include_playoffs=po_flag),
            )
            history_keys.append(k)

    files_written["draft.json"] = _write_json(out_data / "draft.json", h["draft"](league_id=cfg.league_id))
    files_written["backtest.json"] = _write_json(out_data / "backtest.json", h["backtest"]())

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "league_id": boot.get("league_id"),
        "league_name": boot.get("league_name"),
        "season": boot.get("season"),
        "week": boot.get("week"),
        "live_week": boot.get("live_week"),
        "week_start": boot.get("week_start"),
        "week_end": boot.get("week_end"),
        "selected_user": active_user,
        "actions_url": actions_url,
        "history_keys": history_keys,
    }
    files_written["manifest.json"] = _write_json(out_data / "manifest.json", manifest)

    total_bytes = sum(files_written.values())
    return {
        "docs_dir": out_dir,
        "manifest": manifest,
        "files": files_written,
        "total_bytes": total_bytes,
    }
