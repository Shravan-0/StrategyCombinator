"""Canonical OHLCV schema, timestamp parsing and chunked readers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from ..errors import DataError, SchemaError
from ..models import OHLCViolations
from ..paths import open_readonly

CANONICAL_COLUMNS: tuple[str, ...] = ("timestamp", "open", "high", "low", "close", "volume")
PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")
OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
EPOCH_SECONDS_THRESHOLD = 1e11
EPOCH_MILLIS_THRESHOLD = 1e14
EPOCH_MICROS_THRESHOLD = 1e17


@dataclass(frozen=True)
class TimestampSpec:
    column: str = "timestamp"
    format: str = "epoch_seconds"
    timezone: str = "UTC"
    assume_utc_if_naive: bool = True


def detect_epoch_unit(sample: float) -> str:
    magnitude = abs(float(sample))
    if magnitude < EPOCH_SECONDS_THRESHOLD:
        return "epoch_seconds"
    if magnitude < EPOCH_MILLIS_THRESHOLD:
        return "epoch_millis"
    if magnitude < EPOCH_MICROS_THRESHOLD:
        return "epoch_micros"
    raise DataError(
        "Timestamp magnitude suggests nanoseconds, which is not supported. "
        "Convert to seconds/millis/micros before auditing."
    )


def detect_timestamp_format(path: Path) -> str:
    """Peek at the first data row of a CSV; raise for unsupported layouts."""
    with open_readonly(path) as handle:
        header = handle.readline().decode("utf-8-sig").strip().split(",")
        if "timestamp" not in header:
            raise SchemaError(f"{path.name}: no 'timestamp' column in header {header}")
        first = handle.readline().decode("utf-8-sig").strip().split(",")
    if not first:
        raise DataError(f"{path.name}: file has no data rows")
    raw = first[header.index("timestamp")].strip()
    if raw.lstrip("-").isdigit():
        return detect_epoch_unit(float(raw))
    return "iso8601"


def parse_timestamps(values: pd.Series, fmt: str, timezone: str = "UTC") -> np.ndarray:
    """Return int64 UTC epoch seconds; NaN/NaT become -1 so callers can count nulls."""
    if fmt.startswith("epoch_"):
        numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        divisor = {"epoch_seconds": 1.0, "epoch_millis": 1e3, "epoch_micros": 1e6}[fmt]
        seconds = numeric / divisor
        valid = np.isfinite(seconds)
        out = np.full(seconds.shape, -1, dtype=np.int64)
        out[valid] = np.floor(seconds[valid]).astype(np.int64)
        return out

    if fmt == "iso8601":
        if timezone.upper() != "UTC":
            raise DataError("Only UTC ISO-8601 timestamps are supported")
        parsed = pd.to_datetime(values, errors="coerce", utc=True)
        if isinstance(parsed, pd.Series):
            seconds = (parsed - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
            numeric = seconds.to_numpy(dtype="float64", na_value=np.nan)
        else:  # pragma: no cover - defensive
            raise DataError("Unexpected timestamp parse result")
        valid = np.isfinite(numeric)
        out = np.full(numeric.shape, -1, dtype=np.int64)
        out[valid] = np.floor(numeric[valid]).astype(np.int64)
        return out

    raise DataError(f"Unsupported timestamp format: {fmt}")


def epoch_to_iso(seconds: int) -> str:
    return pd.Timestamp(int(seconds), unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def iter_csv_chunks(
    path: Path,
    columns: tuple[str, ...] = CANONICAL_COLUMNS,
    chunk_rows: int = 2_000_000,
    timestamp_format: str = "epoch_seconds",
) -> Iterator[pd.DataFrame]:
    """Stream a CSV in fixed-size chunks read-only; no file is ever written here."""
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be > 0")
    dtype: dict[str, str] = {
        "timestamp": "str" if timestamp_format == "iso8601" else "float64",
        "open": "float64",
        "high": "float64",
        "low": "float64",
        "close": "float64",
        "volume": "float64",
    }
    with open_readonly(path) as handle:
        reader = pd.read_csv(
            handle,
            chunksize=chunk_rows,
            dtype={k: v for k, v in dtype.items() if k in columns},
            usecols=list(columns),
            encoding="utf-8-sig",
            engine="c",
        )
        for chunk in reader:
            yield chunk


def iter_parquet_chunks(
    path: Path,
    chunk_rows: int = 2_000_000,
) -> Iterator[pd.DataFrame]:
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=chunk_rows):
        yield batch.to_pandas()


def iter_frames(
    path: Path,
    fmt: str,
    chunk_rows: int,
    columns: tuple[str, ...] = CANONICAL_COLUMNS,
    timestamp_format: str = "epoch_seconds",
) -> Iterator[pd.DataFrame]:
    if fmt == "csv":
        return iter_csv_chunks(path, columns, chunk_rows, timestamp_format)
    if fmt == "parquet":
        return iter_parquet_chunks(path, chunk_rows)
    raise DataError(f"Unsupported source format: {fmt}")


def normalize_frame(frame: pd.DataFrame, columns: tuple[str, ...], fmt: str, timezone: str = "UTC") -> pd.DataFrame:
    """Canonicalize column order and timestamp dtype without mutating gaps."""
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise SchemaError(f"Missing columns: {missing}")
    out = frame.loc[:, list(columns)].copy()
    ts_col = columns[0]
    out[ts_col] = parse_timestamps(out[ts_col], fmt, timezone)
    for col in columns[1:]:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out


def ohlc_violations(frame: pd.DataFrame) -> OHLCViolations:
    o = frame["open"].to_numpy(dtype="float64")
    h = frame["high"].to_numpy(dtype="float64")
    l = frame["low"].to_numpy(dtype="float64")
    c = frame["close"].to_numpy(dtype="float64")

    nonfinite = ~(np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c))
    finite = ~nonfinite
    nonpositive = finite & ((o <= 0) | (h <= 0) | (l <= 0) | (c <= 0))
    usable = finite & ~nonpositive

    with np.errstate(invalid="ignore"):
        return OHLCViolations(
            high_below_low=int(np.count_nonzero(usable & (h < l))),
            high_below_open=int(np.count_nonzero(usable & (h < o))),
            high_below_close=int(np.count_nonzero(usable & (h < c))),
            low_above_open=int(np.count_nonzero(usable & (l > o))),
            low_above_close=int(np.count_nonzero(usable & (l > c))),
            nonpositive_price=int(np.count_nonzero(nonpositive)),
            nonfinite_price=int(np.count_nonzero(nonfinite)),
        )


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open_readonly(path) as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def file_sha256_generic(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Checksum for project-owned files (processed data, Parquet batches)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()
