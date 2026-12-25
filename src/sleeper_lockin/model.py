"""v6 Two-Stage Hybrid (Minutes x Efficiency + Weighted Context Residual + Skew Quantiles)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from sleeper_lockin.features import MIN_FEAT_IDX, MIN_FEATURE_NAMES, V6_FEATURES, engineer_causal_features
from sleeper_lockin.utils import tier_bucket

IDX_SAVG = V6_FEATURES.index("season_avg_fpts")
IDX_EW5 = V6_FEATURES.index("ewma_5g_fpts")
IDX_EW10 = V6_FEATURES.index("ewma_10g_fpts")
IDX_RSTD = V6_FEATURES.index("rolling_std_10g")
IDX_MIN_AVG = V6_FEATURES.index("minutes_season_avg")
IDX_MIN_EW3 = V6_FEATURES.index("minutes_ewma_3g")
IDX_MIN_EW10 = V6_FEATURES.index("minutes_ewma_10g")
IDX_FPM = V6_FEATURES.index("regressed_fpm")
IDX_SAME_POS_VAC = V6_FEATURES.index("same_pos_min_vacuum")
IDX_FPM_EW5 = V6_FEATURES.index("fpm_ewma_5g")


def _make_debiased(X: np.ndarray) -> np.ndarray:
    """Zero raw level anchors so Ridge/GBDT only learn contextual deltas & momentum."""
    Xd = X.copy()
    momentum = X[:, IDX_EW5] - X[:, IDX_EW10]
    fpm_mom = X[:, IDX_FPM_EW5] - X[:, IDX_FPM]
    Xd[:, IDX_SAVG] = 0.0
    Xd[:, IDX_EW5] = momentum
    Xd[:, IDX_EW10] = 0.0
    Xd[:, IDX_MIN_AVG] = 0.0
    Xd[:, IDX_MIN_EW3] = 0.0
    Xd[:, IDX_MIN_EW10] = 0.0
    Xd[:, IDX_FPM] = 0.0
    Xd[:, IDX_FPM_EW5] = fpm_mom
    return Xd


class LockInHybridModel:
    """v6 Two-Stage Minutes x Efficiency + Weighted Residual + Tier-Conformal Asymmetric Quantiles."""

    def __init__(
        self,
        ridge_l2: float = 45.0,
        max_iter_min: int = 120,
        max_iter_res: int = 120,
        max_iter_q: int = 100,
        min_samples_leaf: int = 45,
        seed: int = 42,
    ) -> None:
        self.ridge_l2 = ridge_l2
        self.max_iter_min = max_iter_min
        self.max_iter_res = max_iter_res
        self.max_iter_q = max_iter_q
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed

        self.min_gbdt_: HistGradientBoostingRegressor | None = None
        self.mu_x_: np.ndarray | None = None
        self.sd_x_: np.ndarray | None = None
        self.beta_: np.ndarray | None = None
        self.res_gbdt_: HistGradientBoostingRegressor | None = None
        self.q16_gbdt_: HistGradientBoostingRegressor | None = None
        self.q84_gbdt_: HistGradientBoostingRegressor | None = None
        self.tier_scales_: dict[int, float] = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
        self.metadata_: dict[str, Any] = {}

    @staticmethod
    def _scale(X: np.ndarray) -> np.ndarray:
        savg = X[:, IDX_SAVG]
        rstd = X[:, IDX_RSTD]
        return np.maximum(3.5, 0.50 * rstd + 0.14 * savg)

    @staticmethod
    def _weights(X: np.ndarray) -> np.ndarray:
        # Upweight Starter/Star tiers so high-usage players remain unbiased
        return 1.0 + 0.04 * np.maximum(0.0, X[:, IDX_SAVG] - 18.0)

    def _anchor(self, X: np.ndarray, pred_min: np.ndarray) -> np.ndarray:
        structural = pred_min * X[:, IDX_FPM]
        w_struct = np.clip(0.45 + 0.12 * X[:, IDX_SAME_POS_VAC], 0.45, 0.78)
        rem_w = 1.0 - w_struct
        return w_struct * structural + rem_w * (0.636 * X[:, IDX_SAVG] + 0.364 * X[:, IDX_EW10])

    def _fit_core(self, X: np.ndarray, y: np.ndarray, y_min: np.ndarray | None = None) -> None:
        w = self._weights(X)

        # Stage A: Predict playing time (minutes)
        target_min = y_min if y_min is not None else X[:, IDX_MIN_EW10]
        min_gbdt = HistGradientBoostingRegressor(
            max_iter=self.max_iter_min,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=2.0,
            random_state=self.seed,
        ).fit(X[:, MIN_FEAT_IDX], target_min)
        pred_min = np.clip(min_gbdt.predict(X[:, MIN_FEAT_IDX]), 4.0, 44.0)

        # Stage B & C: Structural Anchor + Sample-Weighted Ridge + Residual GBDT
        anc = self._anchor(X, pred_min)
        Xd = _make_debiased(X)
        delta = y - anc

        mu_x = Xd.mean(axis=0)
        sd_x = np.maximum(1e-6, Xd.std(axis=0))
        Xs = np.hstack([np.ones((len(Xd), 1)), (Xd - mu_x) / sd_x])
        W_Xs = Xs * w[:, None]

        reg = np.eye(Xs.shape[1]) * self.ridge_l2
        reg[0, 0] = 0.0
        beta = np.linalg.solve(W_Xs.T @ Xs + reg, W_Xs.T @ delta)

        d_ridge = Xs @ beta
        rem = delta - d_ridge

        res_gbdt = HistGradientBoostingRegressor(
            max_iter=self.max_iter_res,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=2.0,
            random_state=self.seed,
        ).fit(Xd, rem, sample_weight=w)

        mu_fit = anc + d_ridge + res_gbdt.predict(Xd)
        scale_fit = self._scale(X)
        z_fit = (y - mu_fit) / scale_fit
        Xq = np.hstack([X, pred_min[:, None]])

        q16_gbdt = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.16,
            max_iter=self.max_iter_q,
            max_depth=3,
            learning_rate=0.06,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=1.0,
            random_state=self.seed,
        ).fit(Xq, z_fit, sample_weight=w)

        q84_gbdt = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.84,
            max_iter=self.max_iter_q,
            max_depth=3,
            learning_rate=0.06,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=1.0,
            random_state=self.seed,
        ).fit(Xq, z_fit, sample_weight=w)

        self.min_gbdt_ = min_gbdt
        self.mu_x_ = mu_x
        self.sd_x_ = sd_x
        self.beta_ = beta
        self.res_gbdt_ = res_gbdt
        self.q16_gbdt_ = q16_gbdt
        self.q84_gbdt_ = q84_gbdt

    def _raw_predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self.min_gbdt_ is not None
        assert self.mu_x_ is not None and self.sd_x_ is not None and self.beta_ is not None
        assert self.res_gbdt_ is not None and self.q16_gbdt_ is not None and self.q84_gbdt_ is not None
        pred_min = np.clip(self.min_gbdt_.predict(X[:, MIN_FEAT_IDX]), 4.0, 44.0)
        anc = self._anchor(X, pred_min)
        Xd = _make_debiased(X)
        Xs = np.hstack([np.ones((len(Xd), 1)), (Xd - self.mu_x_) / self.sd_x_])
        mu = np.maximum(1.0, anc + (Xs @ self.beta_) + self.res_gbdt_.predict(Xd))
        scale = self._scale(X)
        Xq = np.hstack([X, pred_min[:, None]])
        q16_z = self.q16_gbdt_.predict(Xq)
        q84_z = self.q84_gbdt_.predict(Xq)
        return mu, q16_z * scale, q84_z * scale, pred_min

    def fit_with_calibration_slice(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        y_min_train: np.ndarray | None = None,
        cal_frac: float = 0.15,
    ) -> "LockInHybridModel":
        """Fit on train[:split], calibrate conformal scales on train[split:], then refit core."""
        split = max(100, int((1.0 - cal_frac) * len(y_train)))
        if split >= len(y_train) - 40:
            self._fit_core(X_train, y_train, y_min=y_min_train)
            self.tier_scales_ = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
            return self

        ym_fit = y_min_train[:split] if y_min_train is not None else None
        self._fit_core(X_train[:split], y_train[:split], y_min=ym_fit)
        self._calibrate_from_residuals(X_train[split:], y_train[split:])
        self._fit_core(X_train, y_train, y_min=y_min_train)
        return self

    def _calibrate_from_residuals(self, X_cal: np.ndarray, y_cal: np.ndarray) -> None:
        mu_cal, raw_down_signed, raw_up_signed, _ = self._raw_predict(X_cal)
        raw_half = np.maximum(0.4, 0.5 * (raw_up_signed - raw_down_signed))
        scores = np.abs(y_cal - mu_cal) / raw_half
        tiers = tier_bucket(X_cal[:, IDX_SAVG])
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

    def fit_production(
        self,
        raw_df: pd.DataFrame,
        scoring: dict | None = None,
        player_bio_map: dict[str, dict[str, Any]] | None = None,
    ) -> "LockInHybridModel":
        """Train v6.2 with walk-forward OOF conformal calibration across the full dataset."""
        df = engineer_causal_features(raw_df, scoring=scoring, player_bio_map=player_bio_map)
        df = (
            df[df["games_played_prior"] >= 2]
            .sort_values(["game_date", "game_id", "player_key"])
            .reset_index(drop=True)
        )
        X = df[V6_FEATURES].to_numpy(dtype=float)
        y = df["fpts"].to_numpy(dtype=float)
        y_min = df["minutes"].to_numpy(dtype=float)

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
                max_iter_min=self.max_iter_min,
                max_iter_res=self.max_iter_res,
                max_iter_q=self.max_iter_q,
                min_samples_leaf=self.min_samples_leaf,
                seed=self.seed,
            )
            fold_model._fit_core(X[:tr_end], y[:tr_end], y_min=y_min[:tr_end])
            mu_f, d_f, u_f, _ = fold_model._raw_predict(X[te_start:te_end])
            oof_mu.append(mu_f)
            oof_half.append(np.maximum(0.4, 0.5 * (u_f - d_f)))
            oof_y.append(y[te_start:te_end])
            oof_savg.append(X[te_start:te_end, IDX_SAVG])

        self._fit_core(X, y, y_min=y_min)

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

        # Minutes feature effect sizes (standardized Ridge coefficients in minutes per 1-SD shift)
        Xm = X[:, MIN_FEAT_IDX]
        mu_m = Xm.mean(axis=0)
        sd_m = np.maximum(1e-6, Xm.std(axis=0))
        Xms = np.hstack([np.ones((len(Xm), 1)), (Xm - mu_m) / sd_m])
        reg_m = np.eye(Xms.shape[1]) * float(self.ridge_l2)
        reg_m[0, 0] = 0.0
        beta_m = np.linalg.solve(Xms.T @ Xms + reg_m, Xms.T @ y_min)
        min_imp = sorted(
            [
                {"feature": name, "ridge_abs_beta": round(float(abs(b)), 4), "ridge_beta": round(float(b), 4)}
                for name, b in zip(MIN_FEATURE_NAMES, beta_m[1:])
            ],
            key=lambda x: x["ridge_abs_beta"],
            reverse=True,
        )
        fpts_imp = sorted(
            [
                {"feature": name, "ridge_abs_beta": round(float(abs(b)), 4), "ridge_beta": round(float(b), 4)}
                for name, b in zip(V6_FEATURES, self.beta_[1:])
            ],
            key=lambda x: x["ridge_abs_beta"],
            reverse=True,
        ) if self.beta_ is not None else []

        self.metadata_ = {
            "version": "v6.2",
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_training_rows": int(n),
            "n_features": int(len(V6_FEATURES)),
            "seasons": sorted(int(s) for s in df["season"].unique()),
            "date_min": str(df["game_date"].min().date()),
            "date_max": str(df["game_date"].max().date()),
            "features": V6_FEATURES,
            "tier_scales": {str(k): round(v, 4) for k, v in self.tier_scales_.items()},
            "feature_importance": fpts_imp[:15],
            "minutes_feature_importance": min_imp[:12],
        }
        return self

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Predict point estimate, asymmetric 68% interval, effective SD, and minutes."""
        X_arr = np.asarray(X, dtype=float)
        mu, raw_q16_off, raw_q84_off, pred_min = self._raw_predict(X_arr)
        tiers = tier_bucket(X_arr[:, IDX_SAVG])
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
            "pred_minutes": pred_min,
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
