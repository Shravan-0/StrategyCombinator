from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategy_combinator.data.fixtures import generate_ohlcv
from strategy_combinator.data.transform import aggregate_ohlcv, bucket_ids


def test_bucket_ids_align_to_utc_epoch():
    timestamps = np.array([0, 59, 60, 299, 300], dtype=np.int64)
    assert bucket_ids(timestamps, 300).tolist() == [0, 0, 0, 0, 300]


def test_5m_aggregation_matches_manual_values(frame):
    aggregated = aggregate_ohlcv(frame, "5m")
    assert len(aggregated) == 120
    first = aggregated.iloc[0]
    block = frame.iloc[:5]
    base = int(frame["timestamp"].iloc[0])
    assert first["timestamp"] == base
    assert first["open"] == block["open"].iloc[0]
    assert first["high"] == block["high"].max()
    assert first["low"] == block["low"].min()
    assert first["close"] == block["close"].iloc[-1]
    assert first["volume"] == pytest.approx(float(block["volume"].sum()))


def test_1m_aggregation_is_passthrough(frame):
    aggregated = aggregate_ohlcv(frame, "1m")
    assert len(aggregated) == len(frame)
    assert aggregated["timestamp"].tolist() == frame["timestamp"].tolist()
    assert "is_complete" not in aggregated.columns


def test_incomplete_bucket_dropped(frame):
    incomplete = frame.drop(index=[7]).reset_index(drop=True)
    aggregated = aggregate_ohlcv(incomplete, "5m")
    base = int(frame["timestamp"].iloc[0])
    assert len(aggregated) == 119
    assert base + 300 not in aggregated["timestamp"].tolist()


def test_incomplete_bucket_can_be_flagged(frame):
    incomplete = frame.drop(index=[7]).reset_index(drop=True)
    aggregated = aggregate_ohlcv(incomplete, "5m", incomplete="keep_flagged")
    base = int(frame["timestamp"].iloc[0])
    assert len(aggregated) == 120
    assert "is_complete" in aggregated.columns
    flagged = aggregated[~aggregated["is_complete"]]
    assert len(flagged) == 1
    assert flagged.iloc[0]["timestamp"] == base + 300


def test_missing_bucket_not_synthesized(frame):
    truncated = frame.drop(index=range(0, 5)).reset_index(drop=True)
    aggregated = aggregate_ohlcv(truncated, "5m")
    base = int(frame["timestamp"].iloc[0])
    assert aggregated.iloc[0]["timestamp"] == base + 300
    assert len(aggregated) == 119


def test_4h_aggregation_drops_partial_tail(frame):
    aggregated = aggregate_ohlcv(frame, "4h")
    base = int(frame["timestamp"].iloc[0])
    assert len(aggregated) == 2
    assert aggregated["timestamp"].tolist() == [base, base + 14400]


def test_empty_frame_returns_schema():
    result = aggregate_ohlcv(pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"]), "5m")
    assert result.empty
    assert list(result.columns) == ["timestamp", "open", "high", "low", "close", "volume"]


def test_unsorted_input_is_sorted():
    frame = generate_ohlcv(rows=60)
    shuffled = pd.concat([frame.iloc[:30], frame.iloc[30:].iloc[::-1]], ignore_index=True)
    aggregated = aggregate_ohlcv(shuffled, "5m")
    assert aggregated["timestamp"].is_monotonic_increasing
    assert len(aggregated) == 12
