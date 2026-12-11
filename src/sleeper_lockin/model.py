"""v5 Anchor-Residual Hybrid (Ridge + HistGBDT) with OOF Tier-Conformal Calibration."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from sleeper_lockin.features import V5_FEATURES, engineer_causal_features
from sleeper_lockin.utils import tier_bucket


def _make_debiased(X: np.ndarray) -> np.ndarray:
    """Zero out raw level anchors so Ridge/GBDT only learn contextual deltas + momentum."""
    Xd = X.copy()
    momentum = X[:, 2] - X[:, 3]  # ewma_5g_fpts - ewma_10g_fpts
    Xd[:, :4] = 0.0
    Xd[:, 2] = momentum
    return Xd


class LockInHybridModel:
    """Anchor-Residual Hybrid with heteroscedastic normalized quantiles and conformal scaling."""

    def __init__(
        self,
        ridge_l2: float = 45.0,
        max_iter_res: int = 120,
        max_iter_q: int = 100,
        min_samples_leaf: int = 45,
        seed: int = 42,
    ) -> None:
        self.ridge_l2 = ridge_l2
        self.max_iter_res = max_iter_res
        self.max_iter_q = max_iter_q
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed

        self.mu_x_: np.ndarray | None = None
        self.sd_x_: np.ndarray | None = None
        self.beta_: np.ndarray | None = None
        self.res_gbdt_: HistGradientBoostingRegressor | None = None
        self.q16_gbdt_: HistGradientBoostingRegressor | None = None
        self.q84_gbdt_: HistGradientBoostingRegressor | None = None
        self.tier_scales_: dict[int, float] = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
        self.metadata_: dict[str, Any] = {}

    @staticmethod
    def _anchor(X: np.ndarray) -> np.ndarray:
        return 0.55 * X[:, 0] + 0.45 * X[:, 3]

    @staticmethod
    def _scale(X: np.ndarray) -> np.ndarray:
        savg = X[:, 0]
        rstd = X[:, 4]
        return np.maximum(3.5, 0.50 * rstd + 0.14 * savg)

    def _fit_core(self, X: np.ndarray, y: np.ndarray) -> None:
        anc = self._anchor(X)
        Xd = _make_debiased(X)
        delta = y - anc

        mu_x = Xd.mean(axis=0)
        sd_x = np.maximum(1e-6, Xd.std(axis=0))
        Xs = np.hstack([np.ones((len(Xd), 1)), (Xd - mu_x) / sd_x])

        reg = np.eye(Xs.shape[1]) * self.ridge_l2
        reg[0, 0] = 0.0
        beta = np.linalg.solve(Xs.T @ Xs + reg, Xs.T @ delta)

        d_ridge = Xs @ beta
        rem = delta - d_ridge

        res_gbdt = HistGradientBoostingRegressor(
            max_iter=self.max_iter_res,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=2.0,
            random_state=self.seed,
        ).fit(Xd, rem)

        mu_fit = anc + d_ridge + res_gbdt.predict(Xd)
        scale_fit = self._scale(X)
        z_fit = (y - mu_fit) / scale_fit

        q16_gbdt = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.16,
            max_iter=self.max_iter_q,
            max_depth=3,
            learning_rate=0.06,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=1.0,
            random_state=self.seed,
        ).fit(X, z_fit)

        q84_gbdt = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.84,
            max_iter=self.max_iter_q,
            max_depth=3,
            learning_rate=0.06,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=1.0,
            random_state=self.seed,
        ).fit(X, z_fit)

        self.mu_x_ = mu_x
        self.sd_x_ = sd_x
        self.beta_ = beta
        self.res_gbdt_ = res_gbdt
        self.q16_gbdt_ = q16_gbdt
        self.q84_gbdt_ = q84_gbdt

    def _raw_predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.mu_x_ is not None and self.sd_x_ is not None and self.beta_ is not None
        assert self.res_gbdt_ is not None and self.q16_gbdt_ is not None and self.q84_gbdt_ is not None
        anc = self._anchor(X)
        Xd = _make_debiased(X)
        Xs = np.hstack([np.ones((len(Xd), 1)), (Xd - self.mu_x_) / self.sd_x_])
        mu = np.maximum(1.0, anc + (Xs @ self.beta_) + self.res_gbdt_.predict(Xd))
        scale = self._scale(X)
        q16_z = self.q16_gbdt_.predict(X)
        q84_z = self.q84_gbdt_.predict(X)
        return mu, q16_z * scale, q84_z * scale

    def fit_with_calibration_slice(
        self, X_train: np.ndarray, y_train: np.ndarray, cal_frac: float = 0.15
    ) -> "LockInHybridModel":
        """Fit on train[:split] and calibrate conformal scales on train[split:], then refit core."""
        split = max(100, int((1.0 - cal_frac) * len(y_train)))
        if split >= len(y_train) - 40:
            self._fit_core(X_train, y_train)
            self.tier_scales_ = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
            return self

        self._fit_core(X_train[:split], y_train[:split])
        self._calibrate_from_residuals(X_train[split:], y_train[split:])
        self._fit_core(X_train, y_train)
        return self

    def _calibrate_from_residuals(self, X_cal: np.ndarray, y_cal: np.ndarray) -> None:
        mu_cal, raw_down_signed, raw_up_signed = self._raw_predict(X_cal)
        raw_half = np.maximum(0.4, 0.5 * (raw_up_signed - raw_down_signed))
        scores = np.abs(y_cal - mu_cal) / raw_half
        tiers = tier_bucket(X_cal[:, 0])
        global_scale = float(np.quantile(scores, 0.683))
        scales: dict[int, float] = {}
        for tb in (0, 1, 2, 3):
            mask = tiers == tb
            if tb == 3 and int(np.sum(mask)) < 25:
                mask = tiers >= 2
            scales[tb] = (
                float(np.quantile(scores[mask], 0.683)) if int(np.sum(mask)) >= 20 else global_scale
            )
        self.tier_scales_ = scales

    def fit_production(self, raw_df: pd.DataFrame, scoring: dict | None = None) -> "LockInHybridModel":
        """Train v5 with walk-forward OOF conformal calibration across the full dataset."""
        df = engineer_causal_features(raw_df, scoring=scoring)
        df = df[df["games_played_prior"] >= 2].sort_values(["game_date", "game_id", "player_key"]).reset_index(drop=True)
        X = df[V5_FEATURES].to_numpy(dtype=float)
        y = df["fpts"].to_numpy(dtype=float)

        # Build 5 expanding time folds after initial 25% warmup for unbiased OOF conformal calibration
        n = len(df)
        warmup = max(500, int(0.25 * n))
        fold_edges = np.linspace(warmup, n, 6, dtype=int)
        oof_mu: list[np.ndarray] = []
        oof_half: list[np.ndarray] = []
        oof_y: list[np.ndarray] = []
        oof_savg: list[np.ndarray] = []

        for i in range(len(fold_edges) - 1):
            tr_end = fold_edges[i]
            te_start, te_end = fold_edges[i], fold_edges[i + 1]
            if tr_end < 200 or te_end <= te_start:
                continue
            fold_model = LockInHybridModel(
                ridge_l2=self.ridge_l2,
                max_iter_res=self.max_iter_res,
                max_iter_q=self.max_iter_q,
                min_samples_leaf=self.min_samples_leaf,
                seed=self.seed,
            )
            fold_model._fit_core(X[:tr_end], y[:tr_end])
            mu_f, d_f, u_f = fold_model._raw_predict(X[te_start:te_end])
            oof_mu.append(mu_f)
            oof_half.append(np.maximum(0.4, 0.5 * (u_f - d_f)))
            oof_y.append(y[te_start:te_end])
            oof_savg.append(X[te_start:te_end, 0])

        # Fit final core on 100% of rows
        self._fit_core(X, y)

        if oof_mu:
            mu_all = np.concatenate(oof_mu)
            half_all = np.concatenate(oof_half)
            y_all = np.concatenate(oof_y)
            savg_all = np.concatenate(oof_savg)
            scores = np.abs(y_all - mu_all) / half_all
            tiers = tier_bucket(savg_all)
            global_scale = float(np.quantile(scores, 0.683))
            scales: dict[int, float] = {}
            for tb in (0, 1, 2, 3):
                mask = tiers == tb
                if tb == 3 and int(np.sum(mask)) < 25:
                    mask = tiers >= 2
                scales[tb] = (
                    float(np.quantile(scores[mask], 0.683))
                    if int(np.sum(mask)) >= 20
                    else global_scale
                )
            self.tier_scales_ = scales

        self.metadata_ = {
            "version": "v5",
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_training_rows": int(n),
            "seasons": sorted(int(s) for s in df["season"].unique()),
            "date_min": str(df["game_date"].min().date()),
            "date_max": str(df["game_date"].max().date()),
            "features": V5_FEATURES,
            "tier_scales": {str(k): round(v, 4) for k, v in self.tier_scales_.items()},
        }
        return self

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Predict point estimate, asymmetric 68% interval, and effective SD."""
        X_arr = np.asarray(X, dtype=float)
        mu, raw_q16_off, raw_q84_off = self._raw_predict(X_arr)
        tiers = tier_bucket(X_arr[:, 0])
        mult = np.array([self.tier_scales_[int(tb)] for tb in tiers], dtype=float)
        scale = self._scale(X_arr)
        down_sd = np.maximum(0.35 * scale, -raw_q16_off) * mult
        up_sd = np.maximum(0.40 * scale, raw_q84_off) * mult
        q16 = np.maximum(0.0, mu - down_sd)
        q84 = mu + up_sd
        sd = np.maximum(2.0, 0.5 * (down_sd + up_sd))
        return {
            "mu": mu,
            "q16": q16,
            "q84": q84,
            "sd": sd,
            "down_sd": down_sd,
            "up_sd": up_sd,
        }

    def save(self, model_path: Path, meta_path: Path | None = None) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, model_path, compress=3)
        if meta_path:
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(self.metadata_, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, model_path: Path) -> "LockInHybridModel":
        return joblib.load(model_path)
