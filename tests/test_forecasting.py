import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from core.forecasting import RegimeForecaster, build_forecast_dataset


@pytest.fixture(scope="module")
def dataset():
    """Synthetic regime path with one informative feature among noise."""
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=900)
    bear = pd.Series(
        np.r_[np.zeros(400), np.ones(200), np.zeros(300)], index=idx
    ).rolling(10, min_periods=1).mean()
    probs = pd.DataFrame({"bull": 1 - bear, "bear": bear}, index=idx)
    feats = pd.DataFrame(rng.normal(size=(900, 3)), index=idx, columns=["n1", "n2", "n3"])
    feats["signal"] = bear + rng.normal(0, 0.1, 900)
    X, y = build_forecast_dataset(feats, probs, horizon_days=5)
    return X, y, probs


def test_label_alignment_no_lookahead(dataset):
    X, y, probs = dataset
    # label at t must equal the regime condition at t+5, and the last `horizon`
    # rows (whose labels would need future data) must be trimmed
    expected = (probs["bear"].shift(-5) > 0.5).astype(int)
    pd.testing.assert_series_equal(y, expected.loc[y.index], check_names=False)
    assert len(y) == len(probs) - 5
    # regime-path columns are part of the design matrix
    assert {"bull", "bear"}.issubset(X.columns)


@pytest.mark.parametrize("backend", ["xgboost", "lightgbm"])
def test_fit_predict_save_roundtrip(dataset, backend, tmp_path):
    X, y, _ = dataset
    model = RegimeForecaster(backend=backend).fit(X, y)
    proba = model.predict_bear_proba(X)
    assert proba.between(0, 1).all()
    assert roc_auc_score(y, proba) > 0.9  # informative feature must be learned

    imp = model.feature_importance()
    assert set(imp.index) == set(X.columns)

    path = tmp_path / f"{backend}.joblib"
    model.save(path)
    reloaded = RegimeForecaster.load(path)
    assert reloaded.backend == backend
    pd.testing.assert_series_equal(reloaded.predict_bear_proba(X), proba)


def test_unknown_backend_rejected():
    with pytest.raises(ValueError, match="unknown backend"):
        RegimeForecaster(backend="catboost")
