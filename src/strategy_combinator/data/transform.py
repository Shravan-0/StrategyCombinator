"""OHLCV aggregation to higher timeframes with explicit gap handling.

Rules (documented, tested):
- Buckets are aligned to UTC epoch boundaries: floor(timestamp / tf_seconds).
- open = first bar, high = max, low = min, close = last, volume = sum.
- A bucket is complete only if it contains exactly tf_seconds / interval source bars.
- Incomplete buckets (including the partial final bucket) are dropped by default;
  with `keep_flagged` they are kept and marked `is_complete = False`.
- Missing buckets are never synthesized.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..models import TIMEFRAME_SECONDS
from .schema import CANONICAL_COLUMNS, OHLCV_COLUMNS


def timeframe_seconds(timeframe: str) -> int:
    try:
        return TIMEFRAME_SECONDS[timeframe]
    except KeyError as exc:
        raise ValueError(f"Unsupported timeframe: {timeframe}") from exc


def bucket_ids(timestamps: np.ndarray, tf_seconds: int) -> np.ndarray:
    return (timestamps // tf_seconds) * tf_seconds


def aggregate_ohlcv(
    frame: pd.DataFrame,
    timeframe: str,
    *,
    source_interval_seconds: int = 60,
    incomplete: str = "drop",
) -> pd.DataFrame:
    """Aggregate a sorted 1-minute OHLCV frame to `timeframe`."""
    if incomplete not in {"drop", "keep_flagged"}:
        raise ValueError("incomplete must be 'drop' or 'keep_flagged'")
    tf = timeframe_seconds(timeframe)
    expected = max(1, tf // source_interval_seconds)
    if frame.empty:
        columns = list(CANONICAL_COLUMNS)
        if incomplete == "keep_flagged":
            columns.append("is_complete")
        return pd.DataFrame(columns=columns)

    work = frame.loc[:, list(CANONICAL_COLUMNS)].copy()
    ts = work["timestamp"].to_numpy(dtype="int64")
    if ts.size > 1 and np.any(np.diff(ts) < 0):
        work = work.sort_values("timestamp", kind="stable").reset_index(drop=True)
        ts = work["timestamp"].to_numpy(dtype="int64")

    work["_bucket"] = bucket_ids(ts, tf)
    grouped = work.groupby("_bucket", sort=True)
    aggregated = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        _bars=("open", "size"),
    ).reset_index()

    aggregated["is_complete"] = aggregated["_bars"] == expected
    if incomplete == "drop":
        aggregated = aggregated[aggregated["is_complete"]]
    aggregated = aggregated.rename(columns={"_bucket": "timestamp"})
    aggregated = aggregated.loc[:, ["timestamp", *OHLCV_COLUMNS, "is_complete"]]
    aggregated = aggregated.sort_values("timestamp", kind="stable").reset_index(drop=True)

    for col in OHLCV_COLUMNS:
        aggregated[col] = aggregated[col].astype("float64")
    aggregated["timestamp"] = aggregated["timestamp"].astype("int64")
    if incomplete == "drop":
        aggregated = aggregated.drop(columns=["is_complete"])
    return aggregated
