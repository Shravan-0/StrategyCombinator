from __future__ import annotations

import numpy as np
import pandas as pd

from strategy_combinator.data.fixtures import generate_ohlcv, write_fixture_csv
from strategy_combinator.data.schema import ohlc_violations


def test_generation_is_deterministic():
    a = generate_ohlcv(rows=50, seed=123)
    b = generate_ohlcv(rows=50, seed=123)
    pd.testing.assert_frame_equal(a, b)

    c = generate_ohlcv(rows=50, seed=124)
    assert not a["close"].equals(c["close"])


def test_generated_ohlc_is_valid():
    frame = generate_ohlcv(rows=500)
    assert ohlc_violations(frame).total == 0
    assert (frame["volume"] > 0).all()
    assert frame["timestamp"].is_monotonic_increasing
    assert (frame["timestamp"].diff().dropna() == 60).all()


def test_gap_injection_creates_missing_minutes():
    frame = generate_ohlcv(rows=100, gaps=[(10, 3)])
    assert len(frame) == 97
    assert 660 not in frame["timestamp"].tolist()


def test_duplicate_injection():
    frame = generate_ohlcv(rows=50, duplicates=[7])
    assert len(frame) == 51
    assert frame["timestamp"].duplicated().sum() == 1


def test_zero_volume_injection():
    frame = generate_ohlcv(rows=20, zero_volume_at=[4, 5])
    assert (frame["volume"].iloc[4:6] == 0).all()


def test_csv_roundtrip(tmp_path):
    frame = generate_ohlcv(rows=30)
    path = write_fixture_csv(tmp_path / "fixture.csv", frame)
    loaded = pd.read_csv(path)
    assert list(loaded.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert len(loaded) == len(frame)
    np.testing.assert_allclose(loaded["close"], frame["close"], rtol=1e-9)
