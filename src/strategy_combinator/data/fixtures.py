"""Deterministic synthetic OHLCV fixtures for tests and benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .schema import CANONICAL_COLUMNS

DEFAULT_START = "2020-01-01T00:00:00Z"


def generate_ohlcv(
    rows: int = 600,
    start_utc: str = DEFAULT_START,
    interval_seconds: int = 60,
    seed: int = 42,
    start_price: float = 100.0,
    drift: float = 0.0,
    volatility: float = 0.01,
    gaps: Sequence[tuple[int, int]] = (),
    duplicates: Sequence[int] = (),
    out_of_order: bool = False,
    invalid_ohlc_at: Sequence[int] = (),
    null_rows: Sequence[int] = (),
    zero_volume_at: Sequence[int] = (),
) -> pd.DataFrame:
    """Build a valid random-walk OHLCV frame, then inject requested defects.

    Gaps remove rows, which produces genuine missing 1-minute timestamps.
    Duplicates repeat an entire row (same timestamp) at the requested index.
    """
    if rows < 2:
        raise ValueError("rows must be >= 2")
    rng = np.random.default_rng(seed)
    returns = rng.normal(drift, volatility, size=rows)
    closes = start_price * np.exp(np.cumsum(returns))
    opens = np.concatenate(([start_price], closes[:-1]))
    wick = np.abs(rng.normal(0.0, volatility / 2, size=rows)) * closes
    highs = np.maximum(opens, closes) + wick
    lows = np.minimum(opens, closes) - wick
    lows = np.maximum(lows, 0.01)
    volumes = rng.lognormal(mean=0.0, sigma=0.5, size=rows)

    start = pd.Timestamp(start_utc)
    timestamps = (
        start.value // 1_000_000_000 + np.arange(rows, dtype=np.int64) * interval_seconds
    )
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )

    if out_of_order and rows > 3:
        frame.iloc[[2, 3]] = frame.iloc[[3, 2]].to_numpy()

    if gaps:
        drop_indices = {
            index
            for start, count in gaps
            for index in range(start, min(start + count, len(frame)))
        }
        frame = frame.drop(index=sorted(drop_indices))
    frame = frame.reset_index(drop=True)

    for index in invalid_ohlc_at:
        if 0 <= index < len(frame):
            frame.loc[index, "high"] = frame.loc[index, "low"] - 1.0

    for index in null_rows:
        if 0 <= index < len(frame):
            frame.loc[index, "close"] = np.nan

    for index in zero_volume_at:
        if 0 <= index < len(frame):
            frame.loc[index, "volume"] = 0.0

    duplicate_rows = [frame.iloc[index].copy() for index in duplicates if 0 <= index < len(frame)]
    if duplicate_rows:
        frame = pd.concat([frame, pd.DataFrame(duplicate_rows)], ignore_index=True)

    return frame.loc[:, list(CANONICAL_COLUMNS)]


def write_fixture_csv(path: Path, frame: pd.DataFrame) -> Path:
    """Write a synthetic CSV using epoch-second timestamps (project-owned path only)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    export = frame.copy()
    if "timestamp" in export:
        export["timestamp"] = export["timestamp"].astype("int64")
    export.to_csv(path, index=False, float_format="%.10f")
    return path


def make_gap_free_frame(rows: int = 600, start_utc: str = DEFAULT_START) -> pd.DataFrame:
    return generate_ohlcv(rows=rows, start_utc=start_utc)
