"""Gradient-boosted regime forecasting (Shu-Yu-Mulvey 2025, DESIGN.md 4.2).

One classifier per asset predicts P(bear) `horizon` trading days ahead, from
the asset's own features/regime path plus market covariates (market regime
probability, VIX, term/credit spreads, momentum — assembled in notebooks and
passed in as `market_covariates`).

Backend: **XGBoost by default** — the implementation used in the paper (it
cites Chen & Guestrin 2016 explicitly). LightGBM is available as a drop-in
alternate (`backend="lightgbm"`) for cross-checking; both expose identical
sklearn-style APIs, and saved artifacts record which backend produced them.

Hyperparameter selection lives in notebooks; the app refits weekly with
frozen params and only calls predict.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

DEFAULT_PARAMS: dict[str, dict] = {
    "xgboost": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 4,
        "min_child_weight": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "eval_metric": "logloss",
        "verbosity": 0,
    },
    "lightgbm": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 40,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "verbosity": -1,
    },
}


def build_forecast_dataset(
    asset_features: pd.DataFrame,
    asset_regime_probs: pd.DataFrame,
    horizon_days: int = 5,
    market_covariates: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """(X, y) where y = 1 if the asset's bear probability exceeds 0.5 at t+horizon.

    Labels come from the *online* regime path so the dataset is buildable in
    live operation without look-ahead.
    """
    X = asset_features.join(asset_regime_probs, how="inner")
    if market_covariates is not None:
        X = X.join(market_covariates, how="inner")
    bear = asset_regime_probs["bear"].reindex(X.index)
    y = (bear.shift(-horizon_days) > 0.5).astype(int)
    valid = y.index[: len(y) - horizon_days]
    return X.loc[valid], y.loc[valid]


class RegimeForecaster:
    def __init__(self, params: dict | None = None, backend: str = "xgboost"):
        if backend not in DEFAULT_PARAMS:
            raise ValueError(f"unknown backend {backend!r}; use one of {list(DEFAULT_PARAMS)}")
        self.backend = backend
        self.params = {**DEFAULT_PARAMS[backend], **(params or {})}
        self._model = self._build()
        self.feature_names: list[str] | None = None
        self.fitted_range: tuple[str, str] | None = None

    def _build(self):
        if self.backend == "xgboost":
            from xgboost import XGBClassifier

            return XGBClassifier(**self.params)
        from lightgbm import LGBMClassifier

        return LGBMClassifier(**self.params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RegimeForecaster":
        self._model.fit(X, y)
        self.feature_names = list(X.columns)
        self.fitted_range = (str(X.index[0].date()), str(X.index[-1].date()))
        return self

    def predict_bear_proba(self, X: pd.DataFrame) -> pd.Series:
        """P(bear at t+horizon) for each row of X."""
        proba = self._model.predict_proba(X[self.feature_names])[:, 1]
        return pd.Series(proba, index=X.index, name="p_bear")

    def feature_importance(self) -> pd.Series:
        return pd.Series(
            self._model.feature_importances_, index=self.feature_names
        ).sort_values(ascending=False)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "RegimeForecaster":
        return joblib.load(path)
