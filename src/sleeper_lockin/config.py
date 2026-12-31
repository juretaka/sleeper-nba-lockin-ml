"""Configuration management for the Sleeper NBA Lock-In suite."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Walk upward from `start` (or this file) to locate the project root."""
    cur = (start or Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in [cur, *cur.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd().resolve()


@dataclass
class SuiteConfig:
    """Runtime configuration for data, modeling, and Sleeper league sync."""

    league_id: str = "1411447269626003456"
    username: str = "jiraka"
    season: str = "2026"
    n_sims: int = 40_000
    season_sims: int = 10_000
    seed: int = 2026
    root_dir: Path = field(default_factory=find_repo_root)

    @property
    def data_dir(self) -> Path:
        return self.root_dir / "data"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def artifacts_dir(self) -> Path:
        return self.root_dir / "artifacts"

    @property
    def reports_dir(self) -> Path:
        return self.root_dir / "reports"

    @property
    def docs_dir(self) -> Path:
        return self.root_dir / "docs"

    @property
    def game_logs_25_26_path(self) -> Path:
        return self.data_dir / "game_logs_2025_26.parquet"

    @property
    def game_logs_26_27_path(self) -> Path:
        return self.data_dir / "game_logs_2026_27.parquet"

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / "model_v6.joblib"

    @property
    def model_meta_path(self) -> Path:
        return self.artifacts_dir / "model_meta.json"

    @property
    def backtest_report_path(self) -> Path:
        return self.artifacts_dir / "backtest_report.json"

    @property
    def lock_states_path(self) -> Path:
        return self.data_dir / "lock_states.json"

    @property
    def daily_snapshots_path(self) -> Path:
        return self.data_dir / "daily_snapshots.json"

    @property
    def warm_cache_path(self) -> Path:
        return self.cache_dir / "warm_cache.json"

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.cache_dir,
            self.artifacts_dir,
            self.reports_dir,
            self.docs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["root_dir"] = str(self.root_dir)
        return data


def load_config(
    config_path: str | Path | None = None,
    league_id: str | None = None,
    username: str | None = None,
    root_dir: str | Path | None = None,
) -> SuiteConfig:
    """Load SuiteConfig from optional JSON file and environment variable overrides."""
    root = Path(root_dir).resolve() if root_dir else find_repo_root()
    cfg_file = Path(config_path) if config_path else (root / "config.json")
    raw: dict = {}
    if cfg_file.exists():
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))

    resolved_league = (
        league_id
        or os.getenv("SLEEPER_LEAGUE_ID")
        or str(raw.get("league_id", SuiteConfig.league_id))
    )
    resolved_user = (
        username
        or os.getenv("SLEEPER_USERNAME")
        or str(raw.get("username", SuiteConfig.username))
    )
    cfg = SuiteConfig(
        league_id=resolved_league,
        username=resolved_user,
        season=str(os.getenv("SLEEPER_SEASON") or raw.get("season", SuiteConfig.season)),
        n_sims=int(raw.get("n_sims", SuiteConfig.n_sims)),
        season_sims=int(raw.get("season_sims", SuiteConfig.season_sims)),
        seed=int(raw.get("seed", SuiteConfig.seed)),
        root_dir=root,
    )
    cfg.ensure_dirs()
    return cfg
