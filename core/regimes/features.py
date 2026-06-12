"""Return-based features for jump models.

Follows the feature set used in Shu et al.'s jumpmodels examples: for each
halflife, the EWM mean return, EWM downside deviation, and their ratio (an
EWM Sortino). Standardization/clipping happens inside AssetRegimeModel via
the package's own preprocessors so saved models carry their scalers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_features(
    returns: pd.Series, halflives: tuple[int, ...] = (5, 21, 63)
) -> pd.DataFrame:
    feats: dict[str, pd.Series] = {}
    downside = returns.clip(upper=0.0)
    for hl in halflives:
        mean = returns.ewm(halflife=hl).mean()
        dd = np.sqrt(downside.pow(2).ewm(halflife=hl).mean())
        feats[f"ret_ewm_{hl}"] = mean
        feats[f"dd_ewm_{hl}"] = dd
        feats[f"sortino_ewm_{hl}"] = mean / dd.replace(0.0, np.nan)
    out = pd.DataFrame(feats, index=returns.index)
    return out.replace([np.inf, -np.inf], np.nan).dropna()
