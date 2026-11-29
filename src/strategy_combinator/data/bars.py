"""Immutable bar container shared by indicators, rules and backtests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..errors import DataError


@dataclass(frozen=True)
class BarData:
    timestamps: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    month_keys: np.ndarray
    month_starts: np.ndarray
    month_ends: np.ndarray
    month_labels: tuple[str, ...]
    timeframe: str
    symbol: str
    dataset_version: str
    path: str
    coverage_ratio: float = 1.0

    def __len__(self) -> int:
        return int(self.timestamps.size)

    @property
    def count(self) -> int:
        return len(self)

    def price_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "timestamp": self.timestamps,
                "open": self.open,
                "high": self.high,
                "low": self.low,
                "close": self.close,
                "volume": self.volume,
            }
        )

    def first_utc(self) -> str:
        return pd.Timestamp(int(self.timestamps[0]), unit="s", tz="UTC").strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )

    def last_utc(self) -> str:
        return pd.Timestamp(int(self.timestamps[-1]), unit="s", tz="UTC").strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )


def build_bar_data(
    frame: pd.DataFrame,
    *,
    timeframe: str,
    symbol: str,
    dataset_version: str,
    path: str,
) -> BarData:
    if frame.empty:
        raise DataError("cannot build BarData from an empty frame")
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise DataError(f"bar frame missing columns: {missing}")

    timestamps = frame["timestamp"].to_numpy(dtype="int64", copy=True)
    if timestamps.size > 1 and np.any(np.diff(timestamps) <= 0):
        raise DataError("bar timestamps must be strictly increasing and unique")

    months = timestamps.astype("datetime64[s]").astype("datetime64[M]").astype(np.int64)
    month_keys, starts = np.unique(months, return_index=True)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:] - 1
    ends[-1] = timestamps.size - 1
    labels = tuple(str(np.datetime64(int(key), "M")) for key in month_keys)

    from ..models import TIMEFRAME_SECONDS

    interval = TIMEFRAME_SECONDS.get(timeframe)
    if interval is None or interval <= 0:
        diffs = np.diff(timestamps)
        interval = int(np.median(diffs)) if diffs.size else 1
    expected = int((timestamps[-1] - timestamps[0]) // interval + 1) if interval > 0 else timestamps.size
    coverage = min(1.0, timestamps.size / expected) if expected > 0 else 0.0

    return BarData(
        timestamps=timestamps,
        open=frame["open"].to_numpy(dtype=np.float64, copy=True),
        high=frame["high"].to_numpy(dtype=np.float64, copy=True),
        low=frame["low"].to_numpy(dtype=np.float64, copy=True),
        close=frame["close"].to_numpy(dtype=np.float64, copy=True),
        volume=frame["volume"].to_numpy(dtype=np.float64, copy=True),
        month_keys=month_keys.astype(np.int64),
        month_starts=starts.astype(np.int64),
        month_ends=ends.astype(np.int64),
        month_labels=labels,
        timeframe=timeframe,
        symbol=symbol,
        dataset_version=dataset_version,
        path=path,
        coverage_ratio=float(coverage),
    )
