"""The on-disk vintage store is shared by the refit job (writer) and the
dashboard and daily job (readers), possibly in different processes."""

import joblib
import pandas as pd
import pytest

from core.regimes import VintageStore

B = pd.Timestamp("2025-01-01")


def test_a_crash_mid_write_leaves_no_partial_vintage(tmp_path, monkeypatch):
    store = VintageStore(tmp_path, "SPY", "k1")
    store.put(pd.Timestamp("2024-01-01"), {"model": 1})

    def dies(obj, path):
        with open(path, "wb") as fh:
            fh.write(b"half a pickle")
        raise OSError("disk full")

    monkeypatch.setattr(joblib, "dump", dies)
    with pytest.raises(OSError):
        store.put(B, {"model": 2})
    assert store.get(B) is None                                  # not a corrupt file
    assert [p.name for p in store.dir.iterdir() if p.name.startswith(".")] == []


def test_a_reader_never_wipes_a_store_that_is_being_created(tmp_path):
    """A store without its settings marker is mid-creation (or empty): readers
    report 'not fitted', they don't delete it under the writer."""
    store = VintageStore(tmp_path, "SPY", "k1")
    store.dir.mkdir(parents=True)
    joblib.dump({"model": 1}, store.dir / f"{B.date()}.joblib")   # writer got here first
    assert store.get(B) is None
    assert (store.dir / f"{B.date()}.joblib").exists()


def test_vintages_from_other_settings_are_stale(tmp_path):
    VintageStore(tmp_path, "SPY", "k1").put(B, {"model": 1})
    assert VintageStore(tmp_path, "SPY", "k1").get(B) == {"model": 1}
    fresh = VintageStore(tmp_path, "SPY", "k2")                  # e.g. a new train_start
    assert fresh.get(B) is None and not fresh.dir.exists()
    fresh.put(B, {"model": 3})
    assert fresh.get(B) == {"model": 3}


def test_an_unreadable_vintage_reads_as_missing_and_is_discarded(tmp_path):
    store = VintageStore(tmp_path, "SPY", "k1")
    store.put(B, {"model": 1})
    (store.dir / f"{B.date()}.joblib").write_bytes(b"not a pickle")
    assert store.get(B) is None                          # the refit job refits it
    assert not (store.dir / f"{B.date()}.joblib").exists()


def test_a_vintage_is_tied_to_the_returns_it_was_trained_on(tmp_path):
    """Review round 4: a corrected past price left live inference on a fit of
    the old history while a backtest on the corrected history refit."""
    store = VintageStore(tmp_path, "SPY", "k1")
    store.put(B, {"model": 1}, trained_on="returns-v1")
    assert store.get(B, "returns-v1") == {"model": 1}
    assert store.get(B, "returns-v2") is None                         # stale: refit it
