import numpy as np
import pandas as pd
import pytest

from core.regimes import BEAR, BULL, AssetRegimeModel, compute_features


@pytest.fixture(scope="module")
def regime_returns():
    """Bull / bear / bull blocks with regime-appropriate drift and vol."""
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2018-01-02", periods=1500)
    ret = np.concatenate([
        rng.normal(0.0007, 0.008, 700),
        rng.normal(-0.0020, 0.022, 300),
        rng.normal(0.0007, 0.008, 500),
    ])
    return pd.Series(ret, index=idx)


def test_features_shape_and_cleanliness(regime_returns):
    feats = compute_features(regime_returns, halflives=(5, 21, 63))
    assert feats.shape[1] == 9
    assert not feats.isna().any().any()
    assert np.isfinite(feats.to_numpy()).all()


@pytest.fixture(scope="module")
def fitted_model(regime_returns):
    return AssetRegimeModel(jump_penalty=50.0).fit(regime_returns)


def test_cjm_recovers_regimes(fitted_model, regime_returns):
    probs = fitted_model.regime_probabilities(regime_returns, online=False)
    assert list(probs.columns) == [BULL, BEAR]
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    # the middle bear block should be identified as predominantly bear
    # (CJM soft probabilities are deliberately not 0/1 — compare block means)
    bear_block = probs.iloc[750:950][BEAR].mean()
    bull_block = probs.iloc[100:600][BEAR].mean()
    assert bear_block > 0.65
    assert bull_block < 0.20
    assert bear_block - bull_block > 0.55


def test_online_inference_no_lookahead(fitted_model, regime_returns):
    online = fitted_model.regime_probabilities(regime_returns, online=True)
    # online path on truncated data must match the same dates on full data
    truncated = fitted_model.regime_probabilities(regime_returns.iloc[:1000], online=True)
    overlap = truncated.index
    pd.testing.assert_frame_equal(online.loc[overlap], truncated)


def test_current_probabilities_and_roundtrip(tmp_path, fitted_model, regime_returns):
    current = fitted_model.current_probabilities(regime_returns)
    assert current.sum() == pytest.approx(1.0, abs=1e-6)
    assert current[BULL] > 0.5  # series ends in a bull block

    path = tmp_path / "spy_cjm.joblib"
    fitted_model.save(path)
    reloaded = AssetRegimeModel.load(path)
    pd.testing.assert_series_equal(
        reloaded.current_probabilities(regime_returns), current
    )


def test_fit_window_respects_train_start(regime_returns):
    model = AssetRegimeModel(jump_penalty=50.0).fit(regime_returns, train_start="2019-01-01")
    assert model.fitted_range[0] >= "2019-01-01"
    probs = model.regime_probabilities(regime_returns, online=True)
    assert probs.index[0] < pd.Timestamp("2019-01-01")   # inference still spans all data
