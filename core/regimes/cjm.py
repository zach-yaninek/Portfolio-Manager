"""Continuous statistical jump model wrapper (Aydinhan-Kolm-Mulvey-Shu 2024).

Wraps jumpmodels.jump.JumpModel with our feature pipeline so a fitted artifact
bundles model + clipper + scaler and can be applied to fresh data. States are
sorted by cumulative return at fit time, so column 0 is always BULL.

Fitting (and jump-penalty CV) belongs in notebooks; the app only loads
artifacts and runs online inference (DESIGN.md section 1).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from jumpmodels.jump import JumpModel
from jumpmodels.preprocess import DataClipperStd, StandardScalerPD

from core.regimes.features import compute_features

BULL = "bull"
BEAR = "bear"


class AssetRegimeModel:
    """Per-asset (or market) bull/bear CJM over EWM return features."""

    def __init__(
        self,
        jump_penalty: float = 50.0,
        n_regimes: int = 2,
        halflives: tuple[int, ...] = (5, 21, 63),
        clip_std: float = 3.0,
    ):
        self.jump_penalty = jump_penalty
        self.n_regimes = n_regimes
        self.halflives = halflives
        self._clipper = DataClipperStd(mul=clip_std)
        self._scaler = StandardScalerPD()
        self._model = JumpModel(
            n_components=n_regimes, jump_penalty=jump_penalty, cont=True
        )
        self.fitted_range: tuple[str, str] | None = None

    @property
    def regime_names(self) -> list[str]:
        if self.n_regimes == 2:
            return [BULL, BEAR]
        return [f"state_{i}" for i in range(self.n_regimes)]

    def fit(self, returns: pd.Series, train_start: str | None = None) -> "AssetRegimeModel":
        """Fit on ``returns`` (from ``train_start`` when given). Features are
        computed on the full series first so the window's first EWM values
        are warmed up, then the fitting rows are cut to the window."""
        X = compute_features(returns, self.halflives)
        if train_start is not None:
            X = X.loc[train_start:]
        Xp = self._scaler.fit_transform(self._clipper.fit_transform(X))
        self._model.fit(Xp, ret_ser=returns.reindex(X.index), sort_by="cumret")
        self.fitted_range = (str(X.index[0].date()), str(X.index[-1].date()))
        return self

    def _prepare(self, returns: pd.Series) -> pd.DataFrame:
        X = compute_features(returns, self.halflives)
        return self._scaler.transform(self._clipper.transform(X))

    def regime_probabilities(self, returns: pd.Series, online: bool = True) -> pd.DataFrame:
        """Soft regime probabilities per date, columns = regime names.

        online=True uses only past data per date (no look-ahead) — required
        for backtesting and live inference. online=False gives the smoothed
        in-sample path, useful for charts and regime-conditional estimation.
        """
        Xp = self._prepare(returns)
        method = self._model.predict_proba_online if online else self._model.predict_proba
        proba = method(Xp)
        frame = pd.DataFrame(
            proba.values if hasattr(proba, "values") else proba,
            index=Xp.index,
            columns=self.regime_names,
        )
        return frame

    def current_probabilities(self, returns: pd.Series) -> pd.Series:
        return self.regime_probabilities(returns, online=True).iloc[-1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "AssetRegimeModel":
        return joblib.load(path)
