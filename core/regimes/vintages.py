"""Walk-forward model vintages, shared by the backtest and live inference.

At each refit boundary ``b`` (the first day of each year) a jump model is fit
on data strictly before ``b`` and labels the following year *online*; a regime
path is these yearly segments stitched together. The backtest validated
exactly this procedure, so live inference uses the same vintages instead of
relabelling all of history with the newest fit — whose parameters have seen
the later data and would condition the optimizer on a history the backtest
never saw (DESIGN.md 12.1).

Live, vintages are fitted once and cached on disk; online probabilities of
completed years are cached too (they are causal, so they only change if the
input returns are revised — the cache key fingerprints them). Only the current
year is recomputed on each refresh.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from core.regimes.cjm import AssetRegimeModel

MIN_HISTORY = 750   # ~3 years of daily data before a vintage may be fitted
# bump whenever features, the jump-model fit or the stitching change: fitted
# vintages then no longer match the code and are all refitted
MODEL_FORMAT = 1


def refit_boundaries(index: pd.DatetimeIndex, freq: str = "YS") -> pd.DatetimeIndex:
    """Refit dates within an index's span (the backtest's schedule)."""
    return pd.date_range(index[0], index[-1], freq=freq)


def settings_key(cfg) -> str:
    """Everything baked into a fitted vintage; a change makes them stale."""
    return (f"lambda={cfg.jump_penalty}|halflives={list(cfg.feature_halflives)}|"
            f"train_start={cfg.train_start}|k={cfg.n_regimes}|format={MODEL_FORMAT}")


def _fingerprint(returns: pd.Series) -> str:
    values = np.round(returns.to_numpy(dtype=float), 12)
    stamp = f"{returns.index[0]}|{returns.index[-1]}|{len(returns)}".encode()
    return hashlib.md5(stamp + values.tobytes()).hexdigest()[:16]


def _atomic_write(path: Path, write) -> None:
    """Write via a temp file in the same directory, then rename into place: a
    reader (the dashboard, while the refit job writes) sees the old file or
    the new one, never half of one — and a crash leaves no corrupt artifact."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class VintageStore:
    """Fitted vintages (and completed-segment probabilities) for one series.

    Layout: ``<root>/<NAME>/settings.txt``, ``<boundary>.<trained_on>.joblib``
    per vintage (``trained_on`` fingerprints the returns it was fitted on),
    ``<boundary>__<fingerprint>.parquet`` per completed segment. Writes are
    atomic; the settings marker is written before any vintage, so a store
    whose marker is missing holds nothing usable yet.
    """

    def __init__(self, root: Path, name: str, key: str):
        self.dir = Path(root) / name.replace("/", "_")
        self.key = key

    def _marker(self) -> str | None:
        try:
            return (self.dir / "settings.txt").read_text()
        except FileNotFoundError:
            return None

    def _check(self) -> bool:
        """True when the store holds vintages for these settings. Vintages
        fitted under other settings are stale: wiped."""
        marker = self._marker()
        if marker is not None and marker != self.key:
            shutil.rmtree(self.dir, ignore_errors=True)
            return False
        return marker == self.key

    def get(self, boundary: pd.Timestamp, trained_on: str | None = None
            ) -> AssetRegimeModel | None:
        """The vintage for ``boundary`` — if it was fitted on the returns
        ``trained_on`` fingerprints (else it's stale: a corrected or re-based
        price history must refit it, as a backtest on that history would)."""
        if not self._check():
            return None
        path = self._model_path(boundary, trained_on)
        if not path.exists():
            return None
        try:
            return joblib.load(path)
        except Exception:  # corrupt, or pickled by an incompatible library version
            logging.getLogger("pfm.vintages").exception(
                "unreadable vintage %s: discarding it (the refit job refits it)", path)
            path.unlink(missing_ok=True)
            return None

    def clear(self) -> None:
        """Forget every vintage and cached segment of this series."""
        shutil.rmtree(self.dir, ignore_errors=True)

    def put(self, boundary: pd.Timestamp, model: AssetRegimeModel,
            trained_on: str | None = None) -> None:
        if not self._check():
            self.dir.mkdir(parents=True, exist_ok=True)
            _atomic_write(self.dir / "settings.txt", lambda p: p.write_text(self.key))
        path = self._model_path(boundary, trained_on)
        # the fingerprint is part of the file name: one atomic publish, and a
        # reader asking for other training data never sees this model
        _atomic_write(path, lambda p: joblib.dump(model, p))
        for old in [*self.dir.glob(f"{boundary.date()}.*.joblib"),
                    self.dir / f"{boundary.date()}.joblib",      # before fingerprints
                    self.dir / f"{boundary.date()}.trained"]:    # a separate stamp, once
            if old != path:
                old.unlink(missing_ok=True)

    def _model_path(self, boundary: pd.Timestamp, trained_on: str | None) -> Path:
        return self.dir / (f"{boundary.date()}.joblib" if trained_on is None
                           else f"{boundary.date()}.{trained_on}.joblib")

    def segment(self, boundary: pd.Timestamp, fingerprint: str) -> pd.DataFrame | None:
        if not self._check():
            return None
        path = self.dir / f"{boundary.date()}__{fingerprint}.parquet"
        return pd.read_parquet(path) if path.exists() else None

    def put_segment(self, boundary: pd.Timestamp, fingerprint: str,
                    probs: pd.DataFrame) -> None:
        if not self._check():
            return   # no vintages under these settings: nothing to cache against
        keep = f"{boundary.date()}__{fingerprint}.parquet"
        _atomic_write(self.dir / keep, probs.to_parquet)
        for old in self.dir.glob(f"{boundary.date()}__*.parquet"):
            if old.name != keep:
                old.unlink(missing_ok=True)


def stitched_probs(
    returns: pd.Series,
    boundaries: pd.DatetimeIndex,
    cfg,
    min_history: int = MIN_HISTORY,
    store: VintageStore | None = None,
    fit_missing: bool = True,
) -> pd.DataFrame | None:
    """Causal regime-probability path under yearly refits.

    ``returns`` must start at the training start (the backtest's data start):
    each vintage is fit on ``returns`` before its boundary. Without a store,
    every vintage is fitted (the backtest). With a store and
    ``fit_missing=False`` (live inference), returns None if any needed vintage
    is missing — the refit job fits them, inference never does.
    """
    returns = returns.dropna()
    if returns.empty:
        return None
    ends = list(boundaries[1:]) + [returns.index[-1] + pd.Timedelta(days=1)]
    pieces = []
    for start, end in zip(boundaries, ends, strict=True):
        train = returns.loc[: start - pd.Timedelta(days=1)]
        if len(train) < min_history:
            continue
        trained_on = _fingerprint(train) if store is not None else None
        model = store.get(start, trained_on) if store is not None else None
        if model is None:
            if not fit_missing:
                return None
            model = AssetRegimeModel(jump_penalty=cfg.jump_penalty, n_regimes=cfg.n_regimes,
                                     halflives=cfg.feature_halflives).fit(train)
            if store is not None:
                store.put(start, model, trained_on)
        window = returns.loc[: end - pd.Timedelta(days=1)]
        completed = end <= returns.index[-1]
        fp = _fingerprint(window) if (store is not None and completed) else None
        cached = store.segment(start, fp) if fp else None
        if cached is not None:
            pieces.append(cached)
            continue
        piece = model.regime_probabilities(window, online=True).loc[start:]
        if fp:
            store.put_segment(start, fp, piece)
        pieces.append(piece)
    if not pieces:
        return None
    return pd.concat(pieces)
